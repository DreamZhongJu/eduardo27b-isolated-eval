"""CPU unit, boundary, negative, and formal CLI subprocess tests for T-092 Stage 0."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

from t092_homework_screen.t092_client import JudgeRunner, MockJudgeClient, VLLMChatClient, extract_last_boxed, supplement_solve_one
from t092_homework_screen.t092_core import (
    CALIB_DENOM,
    CALIB_MIN_PASS,
    JUDGE_PROMPT_V0,
    SecurityBoundaryError,
    aggregate_votes,
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    assert_resource_limits,
    build_judge_prompt,
    check_author_overlap_3way,
    check_prefilter_similar,
    classify_origin,
    is_answer_only_solution,
    jaccard_5gram_ge_08,
    normalize_digits_for_prefilter,
    parse_judge_vote,
    parse_variants_field,
    write_json_0600,
)
from t092_homework_screen.t092_inventory import parse_quota_net_free_gib, run_inventory
from t092_homework_screen.t092_pipeline import (
    assert_test_tag_gate,
    build_mismatch_pairs,
    export_j002_manifest,
    run_calibration,
    run_screening,
)


GOOD_EX = "A store sells pens for 3 dollars and notebooks for 5 dollars. Total 12 items cost 46 dollars. How many notebooks?"
GOOD_EX_SOL = "Step 1: Let x be pens and y be notebooks. Step 2: x + y = 12 and 3x + 5y = 46. Step 3: Subtract 3(x+y)=36 to get 2y = 10, so y = 5. Answer: \\boxed{5}."


def _make_author_pairs(n: int = 94) -> list:
    out = []
    for i in range(n):
        out.append(
            {
                "pair_id": f"auth_{i:03d}",
                "source_id": f"s{i:03d}",
                "example_sid": f"s{i:03d}",
                "homework_sid": f"s{i:03d}",
                "example": f"Example {i}: buy {i+2} pens and {i+3} notebooks for total {2*i+10} items costing {5*i+20} dollars.",
                "example_solution": GOOD_EX_SOL,
                "homework": f"Homework {i}: buy {i+4} teas and {i+5} cakes for total {2*i+14} items costing {5*i+30} dollars.",
                "homework_solution": "Step 1: Set variables a and b. Step 2: Write total count and cost equations. Step 3: Eliminate a to find b. Answer: \\boxed{6}.",
                "homework_answer": "6",
            }
        )
    return out


class TestT092CoreRules(unittest.TestCase):
    def test_prompt_exact_and_blinding(self) -> None:
        self.assertIn("You compare a HOMEWORK problem with a worked EXAMPLE.", JUDGE_PROMPT_V0)
        self.assertIn('{"label":"A|B|C|D|E","failing_step":"...","copy_works":true|false}', JUDGE_PROMPT_V0)
        rendered = build_judge_prompt(
            example="Solve {x} + 1 = 2.",
            example_solution="Step 1: subtract 1 so x = 1.",
            homework="Solve {y} + 3 = 5.",
            homework_solution="Step 1: subtract 3 so y = 2.",
        )
        self.assertIn("{x}", rendered)
        self.assertNotIn("{example}", rendered)
        for banned in ("origin", "paper_transfer", "student_score", "p_new", "ladder_rank"):
            self.assertNotIn(banned, rendered.lower())

    def test_digit_placeholder_and_jaccard_boundary(self) -> None:
        a = "Buy 3 pens and 5 notebooks for 46 dollars total."
        b = "Buy 7 pens and 9 notebooks for 82 dollars total."
        self.assertEqual(normalize_digits_for_prefilter(a), normalize_digits_for_prefilter(b))
        self.assertTrue(check_prefilter_similar(a, b)["prefilter_hit"])
        # Exact 4/5 = 0.8 boundary via 5-grams: construct two strings with known n-gram counts
        # "abcde" -> {abcde}; test exact 0.8 (inter=4, union=5) vs 0.75 (inter=3, union=4)
        self.assertTrue(jaccard_5gram_ge_08("abcdefghi", "abcdefgh"))  # 4/5 == 0.8 exact!
        self.assertFalse(jaccard_5gram_ge_08("abcdefgh", "abcdefg"))  # 3/4 == 0.75 < 0.8!
        diff = "Find the area of a right triangle with legs 3 and 4."
        self.assertFalse(check_prefilter_similar(a, diff)["prefilter_hit"])

    def test_vote_parser_and_cd_invalidation(self) -> None:
        v_a = parse_judge_vote('1. Match.\n{"label":"A","failing_step":"","copy_works":true}')
        self.assertTrue(v_a.valid and v_a.label == "A")
        v_c_ok = parse_judge_vote('1. New step.\n{"label":"C","failing_step":"Step 2 needs ratio","copy_works":false}')
        self.assertTrue(v_c_ok.valid and v_c_ok.label == "C")
        v_d_copy = parse_judge_vote('{"label":"D","failing_step":"Step 2","copy_works":true}')
        self.assertFalse(v_d_copy.valid)
        self.assertTrue(v_d_copy.parse_ok)
        self.assertEqual(v_d_copy.reason, "invalid_cd_copy_works_true")
        v_c_empty = parse_judge_vote('{"label":"C","failing_step":"   ","copy_works":false}')
        self.assertFalse(v_c_empty.valid)
        self.assertEqual(v_c_empty.reason, "invalid_cd_empty_failing_step")
        v_bad = parse_judge_vote("not json at all")
        self.assertFalse(v_bad.parse_ok)
        v_fenced = parse_judge_vote('Reasoning...\n```json\n{"label":"B","failing_step":"","copy_works":false}\n```')
        self.assertTrue(v_fenced.valid and v_fenced.label == "B")

    def test_vote_aggregation_majority_and_three_distinct(self) -> None:
        va = parse_judge_vote('{"label":"A","failing_step":"","copy_works":true}')
        vb = parse_judge_vote('{"label":"B","failing_step":"","copy_works":false}')
        vc = parse_judge_vote('{"label":"C","failing_step":"step 2","copy_works":false}')
        res_split = aggregate_votes([va, vb, vc])
        self.assertIsNone(res_split["final_label"])
        self.assertEqual(res_split["status"], "no_majority")
        res_maj = aggregate_votes([vc, vc, va])
        self.assertEqual(res_maj["final_label"], "C")
        self.assertFalse(res_maj["unanimous"])
        res_uni = aggregate_votes([vc, vc, vc])
        self.assertEqual(res_uni["final_label"], "C")
        self.assertTrue(res_uni["unanimous"])

    def test_parse_retry_limit_at_most_once(self) -> None:
        calls = {"n": 0}

        def always_bad(prompt: str, seed: Optional[int]) -> str:
            calls["n"] += 1
            return "garbage output"

        jr = JudgeRunner(always_bad)
        res = jr.judge_pair("p")
        # 3 votes * (1 initial + 1 retry) = 6 max calls
        self.assertEqual(calls["n"], 6)
        self.assertEqual(res["retries"], 3)
        self.assertIsNone(res["final_label"])
        self.assertEqual(res["status"], "no_majority")

    def test_real_vllm_adapter_sends_3_keyword_seed_requests(self) -> None:
        import io
        import urllib.request as ur

        captured = []

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=180):
            body = json.loads(req.data.decode("utf-8"))
            captured.append(body)
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": '1. Same steps.\n{"label":"A","failing_step":"","copy_works":true}'
                        }
                    }
                ]
            }
            return _FakeResp(json.dumps(payload).encode("utf-8"))

        orig_open = ur.urlopen
        ur.urlopen = _fake_urlopen
        try:
            client = VLLMChatClient(["http://127.0.0.1:18410"], model="qwen4-35b-a3b", enable_thinking=False)
            jr = JudgeRunner(client.complete, concurrency=1)
            res = jr.judge_pair("test prompt", base_seed=42)
        finally:
            ur.urlopen = orig_open

        self.assertEqual(len(captured), 3)
        self.assertEqual(res["calls"], 3)
        self.assertEqual(res["tech_failures"], 0)
        self.assertEqual(res["final_label"], "A")
        self.assertTrue(res["unanimous"])
        seeds = [b["seed"] for b in captured]
        self.assertEqual(len(set(seeds)), 3)
        for b in captured:
            self.assertIs(b["chat_template_kwargs"]["enable_thinking"], False)
            self.assertEqual(b["max_tokens"], 4096)

    def test_nested_boxed_extraction(self) -> None:
        self.assertEqual(extract_last_boxed(r"Thus the result is \boxed{\frac{1}{2}}."), r"\frac{1}{2}")
        self.assertEqual(extract_last_boxed(r"First \boxed{3}, final \boxed{a + \frac{b}{c+1}}"), r"a + \frac{b}{c+1}")
        self.assertIsNone(extract_last_boxed("no boxed answer here"))

    def test_answer_only_and_supplement_solver(self) -> None:
        self.assertTrue(is_answer_only_solution("\\boxed{42}", "42"))
        self.assertTrue(is_answer_only_solution("42", "42"))
        self.assertTrue(is_answer_only_solution("The final answer is 42.", "42"))
        self.assertTrue(is_answer_only_solution("Answer: 5", None))
        self.assertFalse(is_answer_only_solution(GOOD_EX_SOL, "5"))

        r_ok = supplement_solve_one(
            problem_text="Solve x + 2 = 7.",
            known_answer="5",
            solver_fn=lambda p: "Step 1: Subtract 2 from both sides to get x = 5. Final answer: \\boxed{5}.",
        )
        self.assertEqual(r_ok["status"], "verified")

        r_mismatch = supplement_solve_one(
            problem_text="Solve x + 2 = 7.",
            known_answer="5",
            solver_fn=lambda p: "Step 1: Add 2 to both sides to get x = 9. Final answer: \\boxed{9}.",
        )
        self.assertEqual(r_mismatch["status"], "unverified")

        r_ans_only = supplement_solve_one(
            problem_text="Solve x + 2 = 7.",
            known_answer="5",
            solver_fn=lambda p: "\\boxed{5}",
        )
        self.assertEqual(r_ans_only["status"], "answer_only")

    def test_security_guards_and_resource_limits(self) -> None:
        for bad in ("/data/author494/x", "/data/t049_test/a", "/data/t056_test500/b", "/data/test.parquet", "/data/test.jsonl"):
            with self.assertRaises(SecurityBoundaryError):
                assert_not_test_path(bad)
        self.assertEqual(len(parse_variants_field(json.dumps([{"variant_id": "v1", "problem": "p"}]))), 1)
        self.assertEqual(parse_variants_field(""), [])
        with self.assertRaises(SecurityBoundaryError):
            assert_resource_limits(num_gpus=9, max_wall_seconds=100)
        with self.assertRaises(SecurityBoundaryError):
            assert_resource_limits(num_gpus=8, max_wall_seconds=10801)
        with self.assertRaises(SecurityBoundaryError):
            assert_resource_limits(num_gpus=2, max_wall_seconds=601, smoke=True)
        with self.assertRaises(SecurityBoundaryError):
            assert_no_text_leak_in_summary({"example": "secret problem text"})
        with self.assertRaises(SecurityBoundaryError):
            assert_no_text_leak_in_summary({"p_new": 0.5})
        # vLLM client enforces enable_thinking=False
        client = VLLMChatClient(["http://127.0.0.1:18410"])
        payload = client.build_payload("hi")
        self.assertIs(payload["chat_template_kwargs"]["enable_thinking"], False)

    def test_output_protection_0600_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.json"
            write_json_0600(p, {"ok": True})
            mode = stat.S_IMODE(os.stat(p).st_mode)
            self.assertEqual(mode, 0o600)
            with self.assertRaises(FileExistsError):
                write_json_0600(p, {"ok": False})


class TestT092CalibrationAndScreening(unittest.TestCase):
    def test_calibration_84_fail_vs_85_pass_both_groups(self) -> None:
        author = _make_author_pairs(CALIB_DENOM)
        mismatch = build_mismatch_pairs(author, seed=42)
        # Guarantee zero self-pairs and example_answer preserved
        for mp in mismatch:
            self.assertNotEqual(mp["example_sid"], mp["homework_sid"])
            self.assertIn("example_answer", mp)

        # Helper to simulate exact counts: k_ab author A/B, k_e mismatch E
        def make_judge(k_ab: int, k_e: int) -> JudgeRunner:
            author_idx = {}
            for i, p in enumerate(author):
                author_idx[p["homework"]] = i
            mismatch_map = {}
            for i, p in enumerate(mismatch):
                mismatch_map[(p["example"], p["homework"])] = i

            def script(prompt: str, seed: Optional[int], call_idx: int) -> str:
                # Extract [EXAMPLE] and [HOMEWORK] blocks
                ex_part = prompt.split("[EXAMPLE] ", 1)[1].split("\n[EXAMPLE SOLUTION]", 1)[0]
                hw_part = prompt.split("[HOMEWORK] ", 1)[1].split("\n[HOMEWORK SOLUTION]", 1)[0]
                if (ex_part, hw_part) in mismatch_map:
                    idx = mismatch_map[(ex_part, hw_part)]
                    if idx < k_e:
                        return '{"label":"E","failing_step":"different concept","copy_works":false}'
                    return '{"label":"C","failing_step":"bad miss","copy_works":false}'
                idx = author_idx[hw_part]
                if idx < k_ab:
                    return '{"label":"A","failing_step":"","copy_works":true}'
                return '{"label":"C","failing_step":"step 2","copy_works":false}'

            return JudgeRunner(MockJudgeClient(script))

        with tempfile.TemporaryDirectory() as td:
            # 84/94 author -> FAIL (can revise once)
            r84a = run_calibration(
                author_pairs=author,
                mismatch_pairs=mismatch,
                judge=make_judge(84, 94),
                run_dir=Path(td) / "r84a",
            )
            self.assertFalse(r84a["calib_passed"])
            self.assertFalse(r84a["author_passed"])
            self.assertTrue(r84a["mismatch_passed"])
            self.assertEqual(r84a["status"], "T092_CALIB_FAIL_CAN_REVISE_ONCE")

            # 84/94 mismatch -> FAIL (must follow prior rev 0 failure in same run_dir or fresh rev 0)
            r84m_dir = Path(td) / "r84m"
            run_calibration(
                author_pairs=author,
                mismatch_pairs=mismatch,
                judge=make_judge(94, 84),
                run_dir=r84m_dir,
                prompt_revision=0,
            )
            r84m = run_calibration(
                author_pairs=author,
                mismatch_pairs=mismatch,
                judge=make_judge(94, 84),
                run_dir=r84m_dir,
                prompt_revision=1,
                allow_overwrite=True,
            )
            self.assertFalse(r84m["calib_passed"])
            self.assertEqual(r84m["status"], "T092_CALIB_STOP_FAILED")
            # Re-running rev 0 in same run_dir without allow_overwrite refused!
            with self.assertRaises(SecurityBoundaryError):
                run_calibration(
                    author_pairs=author,
                    mismatch_pairs=mismatch,
                    judge=make_judge(94, 94),
                    run_dir=r84m_dir,
                    prompt_revision=0,
                )

            # Prompt revision >= 2 refused!
            with self.assertRaises(SecurityBoundaryError):
                run_calibration(
                    author_pairs=author,
                    mismatch_pairs=mismatch,
                    judge=make_judge(94, 94),
                    run_dir=Path(td) / "rrev2",
                    prompt_revision=2,
                )

            # 85/94 & 85/94 -> PASS!
            r85 = run_calibration(
                author_pairs=author,
                mismatch_pairs=mismatch,
                judge=make_judge(85, 85),
                run_dir=Path(td) / "r85",
                old_changed_pairs=author[:3],
            )
            self.assertTrue(r85["calib_passed"])
            self.assertEqual(r85["status"], "T092_CALIB_PASS")
            self.assertEqual(r85["author_ab"], CALIB_MIN_PASS)
            self.assertEqual(r85["mismatch_e"], CALIB_MIN_PASS)
            self.assertTrue(r85["old_changed_descriptive"]["descriptive_only"])
            # Spotcheck capped at 5 per A-D
            self.assertLessEqual(r85["spotcheck_counts"]["A"], 5)

    def test_screening_isolation_prefilter_reconcile_resume_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cal_dir = root / "cal"
            author = _make_author_pairs(4)
            mismatch = build_mismatch_pairs(author, seed=42)

            def pass_script(prompt: str, seed: Optional[int], call_idx: int) -> str:
                if "Homework" in prompt and "Example" in prompt:
                    ex_i = prompt.split("Example ", 1)[1].split(":", 1)[0]
                    hw_i = prompt.split("Homework ", 1)[1].split(":", 1)[0]
                    if ex_i == hw_i:
                        return '{"label":"A","failing_step":"","copy_works":true}'
                    return '{"label":"E","failing_step":"diff","copy_works":false}'
                return '{"label":"A","failing_step":"","copy_works":true}'

            run_calibration(
                author_pairs=author,
                mismatch_pairs=mismatch,
                judge=JudgeRunner(MockJudgeClient(pass_script)),
                run_dir=cal_dir,
                expected_denom=4,
                min_pass=4,
            )

            records = [
                # 1. paper_transfer blocked from main exam
                {
                    "source_id": "t1",
                    "variant_id": "v_pt",
                    "origin": "paper_transfer",
                    "ladder_rank": 0,
                    "example": GOOD_EX,
                    "example_solution": GOOD_EX_SOL,
                    "homework": "Different problem entirely about geometry triangles and angles.",
                    "homework_solution": GOOD_EX_SOL,
                },
                # 2. author overlap text blocked even if mislabeled self_generated
                {
                    "source_id": "t1",
                    "variant_id": "v_ov",
                    "origin": "self_generated",
                    "ladder_rank": 1,
                    "example": GOOD_EX,
                    "example_solution": GOOD_EX_SOL,
                    "homework": "Author transfer text about apples and pears costing 10 dollars.",
                    "homework_solution": GOOD_EX_SOL,
                },
                # 3. digit-swap prefilter hit
                {
                    "source_id": "t1",
                    "variant_id": "v_numswap",
                    "origin": "self_generated",
                    "ladder_rank": 0,
                    "example": GOOD_EX,
                    "example_solution": GOOD_EX_SOL,
                    "homework": "A store sells pens for 7 dollars and notebooks for 9 dollars. Total 20 items cost 156 dollars. How many notebooks?",
                    "homework_solution": GOOD_EX_SOL,
                },
                # 4. qualified C
                {
                    "source_id": "t1",
                    "variant_id": "v_c",
                    "origin": "self_generated",
                    "ladder_rank": 0,
                    "example": GOOD_EX,
                    "example_solution": GOOD_EX_SOL,
                    "homework": "CHANGED_KEY Folders are twice the pens. Write a three-variable system and solve.",
                    "homework_solution": "Step 1: Let f be folders. Step 2: x=2f. Step 3: Solve 3f+y=12 and 11f+5y=46. Answer: \\boxed{4}.",
                },
                # 5. qualified D
                {
                    "source_id": "t1",
                    "variant_id": "v_d",
                    "origin": "self_generated",
                    "ladder_rank": 2,
                    "example": GOOD_EX,
                    "example_solution": GOOD_EX_SOL,
                    "homework": "DIFF_METHOD Find all nonnegative integer pairs buying pens and notebooks summing to 46.",
                    "homework_solution": "Step 1: Solve linear Diophantine 3x+5y=46. Step 2: List valid pairs. Answer: \\boxed{3}.",
                },
                # 6. missing solution with failed supplement
                {
                    "source_id": "t2",
                    "variant_id": "v_miss",
                    "origin": "self_generated",
                    "ladder_rank": 1,
                    "example": GOOD_EX,
                    "example_solution": GOOD_EX_SOL,
                    "homework": "UNIQUE_MISSING Compute something with unknown steps and check.",
                    "homework_solution": "",
                    "homework_answer": "99",
                },
                # 7. excluded Dev-500 overlap
                {
                    "source_id": "dev_excl",
                    "variant_id": "v_ex",
                    "origin": "self_generated",
                    "ladder_rank": 1,
                    "example": GOOD_EX,
                    "example_solution": GOOD_EX_SOL,
                    "homework": "Should be skipped due to dev exclusion.",
                    "homework_solution": GOOD_EX_SOL,
                },
            ]

            def scr_script(prompt: str, seed: Optional[int], call_idx: int) -> str:
                if "DIFF_METHOD" in prompt:
                    return '{"label":"D","failing_step":"must use Diophantine method","copy_works":false}'
                if "CHANGED_KEY" in prompt:
                    return '{"label":"C","failing_step":"new relation x=2f","copy_works":false}'
                return '{"label":"A","failing_step":"","copy_works":true}'

            out_dir = root / "scr"
            res = run_screening(
                split="train",
                records=records,
                judge=JudgeRunner(MockJudgeClient(scr_script)),
                run_dir=out_dir,
                calib_lock_path=cal_dir / "calib_lock.json",
                author_transfer_by_sid={"t1": "Author transfer text about apples and pears costing 10 dollars."},
                exclude_sids={"dev_excl"},
                t065_ref_sids={"t1"},
                is_mock=True,
            )
            self.assertEqual(res["rc"], 0)
            self.assertTrue(res["reconcile_ok"])
            self.assertEqual(res["outcomes"]["excluded_paper_transfer"], 2)
            self.assertEqual(res["outcomes"]["excluded_overlap_sids"], 1)
            self.assertEqual(res["outcomes"]["prefilter_dropped"], 1)
            self.assertEqual(res["outcomes"]["missing_sol_dropped"], 1)
            self.assertEqual(res["kept_c"], 1)
            self.assertEqual(res["kept_d"], 1)
            self.assertEqual(res["allocation"]["qualified_ge2_problems"], 1)
            self.assertEqual(res["allocation"]["qualified_ge2_t065_intersection"], 1)
            self.assertTrue(res["allocation"]["need_supplement_gen"])

            # 5) Test resume preserves spotcheck and accumulates calls
            res_r1 = run_screening(
                split="train",
                records=records,
                judge=JudgeRunner(MockJudgeClient(scr_script)),
                run_dir=root / "scr_resume",
                calib_lock_path=cal_dir / "calib_lock.json",
                author_transfer_by_sid={"t1": "Author transfer text about apples and pears costing 10 dollars."},
                exclude_sids={"dev_excl"},
                t065_ref_sids={"t1"},
                is_mock=True,
            )
            spot_before = (root / "scr_resume" / "screen_train_spotcheck_server_only.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(spot_before), 2)
            extra = list(records) + [{
                "source_id": "t3",
                "variant_id": "v_c2",
                "origin": "self_generated",
                "ladder_rank": 0,
                "example": GOOD_EX,
                "example_solution": GOOD_EX_SOL,
                "homework": "CHANGED_KEY New constraint on folders.",
                "homework_solution": "Step 1: Let f be folders. Step 2: Solve for f. Answer: \\boxed{2}.",
            }]
            res_r2 = run_screening(
                split="train",
                records=extra,
                judge=JudgeRunner(MockJudgeClient(scr_script)),
                run_dir=root / "scr_resume",
                calib_lock_path=cal_dir / "calib_lock.json",
                author_transfer_by_sid={"t1": "Author transfer text about apples and pears costing 10 dollars."},
                exclude_sids={"dev_excl"},
                t065_ref_sids={"t1"},
                resume=True,
                concurrency=2,
                is_mock=True,
            )
            spot_after = (root / "scr_resume" / "screen_train_spotcheck_server_only.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(spot_after), 3)
            self.assertEqual(res_r2["calls"], res_r1["calls"] + 3)
            self.assertEqual(res_r2["remaining_per_problem_hist"], {"0": 1, "1": 1, "2": 1})  # t2=0, t3=1, t1=2; dev_excl excluded!

            # Also test is_mock=False refuses calib_lock created with expected_denom != 94
            with self.assertRaises(SecurityBoundaryError):
                run_screening(
                    split="train",
                    records=records,
                    judge=JudgeRunner(MockJudgeClient(scr_script)),
                    run_dir=root / "scr_mock_refused",
                    calib_lock_path=cal_dir / "calib_lock.json",
                    exclude_sids={"dev_excl"},
                    is_mock=False,
                    allow_mock_calib=False,
                )

            # Prompt tampering rejected even if version matches!
            with self.assertRaises(SecurityBoundaryError):
                run_screening(
                    split="train",
                    records=records,
                    judge=JudgeRunner(MockJudgeClient(scr_script)),
                    run_dir=root / "scr_tamper",
                    calib_lock_path=cal_dir / "calib_lock.json",
                    prompt_template=JUDGE_PROMPT_V0 + "\nExtra line",
                    allow_mock_calib=True,
                )

            # Resume meta mismatch rejected!
            with self.assertRaises(SecurityBoundaryError):
                run_screening(
                    split="train",
                    records=records,
                    judge=JudgeRunner(MockJudgeClient(scr_script)),
                    run_dir=root / "scr_resume",
                    calib_lock_path=cal_dir / "calib_lock.json",
                    prompt_version="v_other",
                    resume=True,
                    allow_mock_calib=True,
                )

            # Test split rejected!
            with self.assertRaises(SecurityBoundaryError):
                run_screening(
                    split="test",
                    records=records,
                    judge=JudgeRunner(MockJudgeClient(scr_script)),
                    run_dir=root / "scr_test",
                    calib_lock_path=cal_dir / "calib_lock.json",
                    is_mock=True,
                )

    def test_v5_supplement_ledger_and_table1(self) -> None:
        from t092_homework_screen.t092_supplement import (
            attach_solved_solutions,
            build_solve_queue_and_base_records,
            render_table1_markdown,
            run_batch_solve,
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_p = root / "val.jsonl"
            val_p.write_text(json.dumps({
                "source_id": "d1", "problem": GOOD_EX, "answer": "5",
                "variants": json.dumps([
                    {"variant_id": "v_self", "problem": "CHANGED_KEY self hw", "answer": "4", "ladder_rank": 0},
                    {"variant_id": "v_pt", "problem": "paper hw", "answer": "5", "ladder_rank": 0},
                ]),
            }) + "\n", encoding="utf-8")
            dev_ref_p = root / "dev_ref.jsonl"
            dev_ref_p.write_text(json.dumps({
                "problem_id": "d1", "ground_truth_solution": GOOD_EX_SOL, "ground_truth_answer": "5", "verified_attempt": 0,
            }) + "\n", encoding="utf-8")
            auth_p = root / "auth.json"
            auth_p.write_text(json.dumps({"d1": {"transfer_problem": "tea and cake", "transfer_answer": "6"}}), encoding="utf-8")
            train_p = root / "train.jsonl"
            train_p.write_text(json.dumps({
                "source_id": "t1", "problem": GOOD_EX, "answer": "5",
                "variants": json.dumps([
                    {"variant_id": "tv_self", "problem": "DIFF_METHOD train hw", "answer": "7", "ladder_rank": 2},
                    {"variant_id": "tv_pt", "problem": "train pt", "answer": "5", "ladder_rank": 0},
                ]),
            }) + "\n", encoding="utf-8")
            t65_p = root / "t65_ref.jsonl"
            t65_p.write_text(json.dumps({"source_id": "t1", "verified": True, "ref_solution": GOOD_EX_SOL, "source_answer": "5"}) + "\n", encoding="utf-8")
            t23_p = root / "t23.jsonl"
            t23_p.write_text(
                json.dumps({"source_id": "d1", "variants": [{"variant_id": "v_self", "origin": "self_generated"}, {"variant_id": "v_pt", "origin": "paper_transfer"}]}) + "\n"
                + json.dumps({"source_id": "t1", "variants": [{"variant_id": "tv_self", "origin": "self_generated"}, {"variant_id": "tv_pt", "origin": "paper_transfer"}]}) + "\n",
                encoding="utf-8",
            )
            d5_p = root / "d5.jsonl"
            d5_p.write_text(json.dumps({"source_id": "other_d5"}) + "\n", encoding="utf-8")

            prep_dir = root / "prep"
            pa = build_solve_queue_and_base_records(
                val_path=val_p, dev_ref_path=dev_ref_p, author_lookup_path=auth_p,
                train_path=train_p, t065_ref_path=t65_p, t023_measured_path=t23_p,
                dev500_ids_path=d5_p, out_dir=prep_dir,
            )
            self.assertEqual(pa["status"], "T092_PREPARE_ALL_OK")
            self.assertEqual(pa["solve_queue_total"], 3)  # auth_hw|d1, dev_hw|d1|v_self, train_hw|t1|tv_self

            sol_out = root / "solved.jsonl"
            bs = run_batch_solve(
                queue_path=prep_dir / "solve_queue.jsonl",
                out_path=sol_out,
                summary_path=root / "solve_sum.json",
                solver_fn=lambda p: "Step 1: Analyze carefully. Step 2: Compute result. Final answer: \\boxed{6}." if "tea and cake" in p else (
                    "Step 1: Analyze carefully. Step 2: Compute result. Final answer: \\boxed{4}." if "self hw" in p else
                    "Step 1: Analyze carefully. Step 2: Compute result. Final answer: \\boxed{7}."
                ),
                verify_fn=lambda s, g: f"\\boxed{{{g}}}" in s,
                concurrency=2,
            )
            self.assertEqual(bs["verified_total"], 3)
            att = attach_solved_solutions(in_jsonl=prep_dir / "dev_author_94_base.jsonl", solved_jsonl=sol_out, out_jsonl=root / "auth_ready.jsonl")
            self.assertEqual(att["ready_both_sol"], 1)

            md = render_table1_markdown(
                calib_summary={"calib_passed": True, "calib_denom": 94, "author_ab": 90, "mismatch_e": 92},
                dev_summary={"outcomes": {"A": 10, "prefilter_dropped": 2, "B": 5, "C": 25, "D": 3, "E": 1}, "duplicate_kept_deduped": 0, "allocation": {"qualified_ge1_problems": 28}},
                train_summary={"outcomes": {"A": 100, "prefilter_dropped": 50, "B": 20, "C": 300, "D": 40, "E": 10, "excluded_paper_transfer": 1105}, "duplicate_kept_deduped": 0, "allocation": {"qualified_ge2_problems": 0, "qualified_ge2_t065_intersection": 0}},
            )
            self.assertIn("90 / 94", md)
            self.assertIn("92 / 94", md)
            self.assertIn("题少，只看方向", md)
            self.assertNotIn("T-065", md)
            self.assertNotIn("t061", md)

    def test_test_tag_gate_blocked(self) -> None:
        with self.assertRaises(SecurityBoundaryError):
            assert_test_tag_gate(freeze_manifest_path=None, dual_review_approved=False, owner_approved_test_tag=False)

    def test_inventory_synthetic_no_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t065_ref = root / "ref_solutions_300.jsonl"
            t065_ref.write_text(
                json.dumps({"source_id": "s1", "verified": True, "ref_solution": GOOD_EX_SOL}) + "\n"
                + json.dumps({"source_id": "s2", "verified": True, "ref_solution": "\\boxed{5}"}) + "\n"
                + json.dumps({"source_id": "s3_nover", "ref_solution": GOOD_EX_SOL}) + "\n"
                + json.dumps({"source_id": "s4_false", "verified": False, "ref_solution": GOOD_EX_SOL}) + "\n",
                encoding="utf-8",
            )
            train_j = root / "train.jsonl"
            train_j.write_text(
                json.dumps({"source_id": "s1", "problem": GOOD_EX, "variants": [{"variant_id": "v1", "problem": "hw1"}]}) + "\n"
                + json.dumps({"source_id": "s_str", "problem": GOOD_EX, "variants": json.dumps([{"variant_id": "v2", "problem": "hw2"}])}) + "\n",
                encoding="utf-8",
            )
            inv = run_inventory(base_dir=root, shm_dir=root, train_path=train_j, t065_ref_path=t065_ref)
            self.assertEqual(inv["status"], "T092_INVENTORY_OK")
            self.assertEqual(inv["rc"], 0)
            self.assertEqual(inv["t065_ref_solutions"]["verified_complete_sids"], 1)
            self.assertEqual(inv["t065_ref_solutions"]["missing_verified_rows"], 1)
            self.assertEqual(inv["t065_ref_solutions"]["verified_false_rows"], 1)
            self.assertEqual(inv["t065_ref_solutions"]["answer_only_rows"], 1)
            self.assertEqual(inv["train_pool"]["joinable_with_t065_ref"], 1)
            self.assertEqual(inv["train_pool"]["total_variants"], 2)

            # Corrupt JSONL -> load_error MUST fail inventory (never report OK!)
            bad_train = root / "bad_train.jsonl"
            bad_train.write_text("{corrupt json\n", encoding="utf-8")
            inv_bad = run_inventory(base_dir=root, shm_dir=root, train_path=bad_train, t065_ref_path=t065_ref)
            self.assertEqual(inv_bad["status"], "T092_INVENTORY_FAILED")
            self.assertEqual(inv_bad["rc"], 1)
            self.assertGreaterEqual(inv_bad["failures"], 1)

            # Quota parser
            q = parse_quota_net_free_gib("Filesystem space quota limit\n/dev/nvme1n1 294G 300G 500G\n")
            self.assertTrue(q["parsed"])
            self.assertEqual(q["soft_net_free_gib"], 6.0)
            self.assertTrue(q["under_15gib_soft_warn"])

    def test_inventory_missing_extra_info_blocks_full_read(self) -> None:
        import sys
        import types
        fake_pq = types.ModuleType("pyarrow.parquet")

        class _FakeSchema:
            names = ["source_id", "p_new", "student_score"]

        fake_pq.read_schema = lambda _p: _FakeSchema()
        called_cols = []
        fake_pq.read_table = lambda _p, columns=None: called_cols.append(columns)
        fake_pa = types.ModuleType("pyarrow")
        fake_pa.parquet = fake_pq
        old_pa, old_pq = sys.modules.get("pyarrow"), sys.modules.get("pyarrow.parquet")
        sys.modules["pyarrow"] = fake_pa
        sys.modules["pyarrow.parquet"] = fake_pq
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                pq_file = root / "no_extra_info.parquet"
                pq_file.write_bytes(b"PAR1")
                inv = run_inventory(base_dir=root, shm_dir=root, train_path=pq_file)
                self.assertEqual(inv["status"], "T092_INVENTORY_FAILED")
                self.assertEqual(inv["rc"], 1)
                self.assertEqual(inv["train_pool"]["load_error"], "ValueError")
                self.assertEqual(called_cols, [])  # MUST NOT fall back to read_table(columns=None)!
        finally:
            if old_pa is None:
                sys.modules.pop("pyarrow", None)
            else:
                sys.modules["pyarrow"] = old_pa
            if old_pq is None:
                sys.modules.pop("pyarrow.parquet", None)
            else:
                sys.modules["pyarrow.parquet"] = old_pq

    def test_classify_origin_never_guesses_from_variant_id(self) -> None:
        self.assertEqual(classify_origin({"variant_id": "self_generated_v1"}, sid="s1"), "unknown")
        self.assertEqual(classify_origin({"variant_id": "self_123"}, sid="s1"), "unknown")
        self.assertEqual(classify_origin({"variant_id": "v1", "origin": "self_generated"}, sid="s1"), "self_generated")
        self.assertEqual(classify_origin({"variant_id": "v1"}, sid="s1", origin_map={("s1", "v1"): "paper_transfer"}), "paper_transfer")

    def test_prepare_calib_and_external_history_file(self) -> None:
        from t092_homework_screen.t092_prepare import prepare_calibration_inputs
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            val_p = root / "val.jsonl"
            val_p.write_text(
                json.dumps({"source_id": "d1", "problem": GOOD_EX, "answer": "5"}) + "\n",
                encoding="utf-8",
            )
            ref_p = root / "ref.jsonl"
            ref_p.write_text(
                json.dumps({"source_id": "d1", "verified": True, "ref_solution": GOOD_EX_SOL, "source_answer": "5"}) + "\n",
                encoding="utf-8",
            )
            auth_p = root / "auth.json"
            auth_p.write_text(
                json.dumps({"d1": {"transfer_problem": "Transfer problem about tea and cake.", "transfer_answer": "6"}}),
                encoding="utf-8",
            )
            prep = prepare_calibration_inputs(
                val_path=val_p,
                dev_ref_path=ref_p,
                author_lookup_path=auth_p,
                out_dir=root / "prep",
                solver_fn=lambda _p: "Step 1: Set equations. Step 2: Solve cleanly. Final answer: \\boxed{6}.",
                verify_fn=lambda s, g: "\\boxed{6}" in s and g == "6",
            )
            self.assertEqual(prep["status"], "T092_PREPARE_CALIB_OK")
            self.assertEqual(prep["total_pairs"], 1)
            self.assertEqual(prep["ready_both_solutions"], 1)
            self.assertEqual(prep["counts"]["supplemented_hw_sol"], 1)

            # External history_file enforces rev0 -> rev1 across separate fresh RUN_DIRs!
            hist_f = root / "shared_hist.json"
            author = _make_author_pairs(4)
            mismatch = build_mismatch_pairs(author, seed=42)
            fail_j = JudgeRunner(MockJudgeClient(lambda p, seed=None, i=0: '{"label":"A","failing_step":"","copy_works":true}'))
            run_calibration(author_pairs=author, mismatch_pairs=mismatch, judge=fail_j, run_dir=root / "cal_rev0", expected_denom=4, min_pass=4, prompt_revision=0, history_file=hist_f)
            r1 = run_calibration(author_pairs=author, mismatch_pairs=mismatch, judge=fail_j, run_dir=root / "cal_rev1", expected_denom=4, min_pass=4, prompt_revision=1, history_file=hist_f)
            self.assertEqual(r1["status"], "T092_CALIB_STOP_FAILED")
            with self.assertRaises(SecurityBoundaryError):
                run_calibration(author_pairs=author, mismatch_pairs=mismatch, judge=fail_j, run_dir=root / "cal_rev1_dup", expected_denom=4, min_pass=4, prompt_revision=1, history_file=hist_f)

    def test_export_j002_manifest_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man_in = root / "screen_train_manifest.jsonl"
            man_in.write_text(
                json.dumps({
                    "run_batch_id": "batch_test_01",
                    "split": "train",
                    "source_id": "t1",
                    "qualified": [
                        {"variant_id": "v_c", "label": "C", "difficulty": "easy"},
                        {"variant_id": "v_c_dup", "label": "C", "difficulty": "easy"},
                        {"variant_id": "v_d", "label": "D", "difficulty": "hard"},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            recs = [
                {"source_id": "t1", "variant_id": "v_c", "origin": "self_generated", "example": GOOD_EX, "example_answer": "5", "homework": "hw C", "homework_answer": "4"},
                {"source_id": "t1", "variant_id": "v_c_dup", "origin": "self_generated", "example": GOOD_EX, "example_answer": "5", "homework": "  hw  c ", "homework_answer": "4"},
                {"source_id": "t1", "variant_id": "v_d", "origin": "self_generated", "example": GOOD_EX, "example_answer": "5", "homework": "hw D", "homework_answer": "3"},
            ]
            sum_ok = root / "summary_ok.json"
            sum_ok.write_text(json.dumps({"run_batch_id": "batch_test_01", "split": "train", "partial": False, "reconcile_ok": True, "processed_records": 3, "total_records": 3, "failures": 0}), encoding="utf-8")
            sum_part = root / "summary_part.json"
            sum_part.write_text(json.dumps({"run_batch_id": "batch_test_01", "split": "train", "partial": True, "reconcile_ok": True, "processed_records": 2, "total_records": 3, "failures": 0}), encoding="utf-8")

            # Partial summary refused!
            with self.assertRaises(SecurityBoundaryError):
                export_j002_manifest(split="train", screen_manifest_path=man_in, screen_summary_path=sum_part, records=recs, out_jsonl_path=root / "bad.jsonl", enforce_min_threshold=False)

            out_j = root / "j002_train.jsonl"
            res_below = export_j002_manifest(
                split="train",
                screen_manifest_path=man_in,
                screen_summary_path=sum_ok,
                records=recs,
                out_jsonl_path=root / "j002_blocked.jsonl",
                t065_ref_map={"t1": GOOD_EX_SOL},
                enforce_min_threshold=True,
            )
            self.assertEqual(res_below["status"], "T092_EXPORT_J002_BELOW_MIN_NEED_SUPPLEMENT")
            self.assertEqual(res_below["rc"], 2)
            self.assertFalse(res_below["manifest_written"])
            self.assertFalse((root / "j002_blocked.jsonl").exists())

            res = export_j002_manifest(
                split="train",
                screen_manifest_path=man_in,
                screen_summary_path=sum_ok,
                records=recs,
                out_jsonl_path=out_j,
                t065_ref_map={"t1": GOOD_EX_SOL},
                enforce_min_threshold=False,
            )
            self.assertEqual(res["status"], "T092_EXPORT_J002_OK")
            self.assertEqual(res["exported_problems"], 1)
            self.assertEqual(res["exported_with_t065_ref"], 1)
            row = json.loads(out_j.read_text(encoding="utf-8").strip())
            self.assertEqual(row["split"], "train")
            self.assertEqual(row["ref_solution_source"], "t065_reused")
            self.assertEqual(len(row["homeworks"]), 2)  # duplicate hw C dropped!
            self.assertEqual(row["homeworks"][0]["source_type"], "self_built")
            self.assertEqual(row["homeworks"][0]["grade_label"], "C")

            # Empty homework answer dropped -> insufficient hw -> 0 exported
            recs_no_ans = [dict(r, homework_answer="") if r["variant_id"] == "v_d" else r for r in recs]
            res_ea = export_j002_manifest(
                split="train", screen_manifest_path=man_in, screen_summary_path=sum_ok,
                records=recs_no_ans, out_jsonl_path=root / "j002_ea.jsonl", enforce_min_threshold=False,
            )
            self.assertEqual(res_ea["exported_problems"], 0)
            self.assertEqual(res_ea["skipped_empty_hw_answer"], 1)

    def test_cli_end_to_end_subprocess(self) -> None:
        repo_root = Path(__file__).resolve().parent
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = str(repo_root)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            author_path = root / "author.jsonl"
            author_path.write_text(
                "\n".join(json.dumps(r) for r in _make_author_pairs(4)) + "\n",
                encoding="utf-8",
            )
            mismatch_pairs = build_mismatch_pairs(_make_author_pairs(4), seed=42)
            for mp in mismatch_pairs:
                mp["homework"] = "MISMATCH_TAG " + mp["homework"]
            mismatch_path = root / "mismatch.jsonl"
            mismatch_path.write_text(
                "\n".join(json.dumps(r) for r in mismatch_pairs) + "\n",
                encoding="utf-8",
            )

            # 1) CLI inventory
            p_inv = subprocess.run(
                [sys.executable, "-B", "-m", "t092_homework_screen.t092_cli", "inventory", "--base-dir", str(root), "--shm-dir", str(root)],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_inv.returncode, 0, msg=p_inv.stdout + p_inv.stderr)
            self.assertIn("status: T092_INVENTORY_OK", p_inv.stdout)

            # 2) CLI calibrate (pass)
            cal_dir = root / "cal"
            p_cal = subprocess.run(
                [
                    sys.executable, "-B", "-m", "t092_homework_screen.t092_cli", "calibrate",
                    "--author-pairs", str(author_path),
                    "--mismatch-pairs", str(mismatch_path),
                    "--run-dir", str(cal_dir),
                    "--expected-denom", "4",
                    "--min-pass", "4",
                    "--mock-mode", "calib_pass",
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_cal.returncode, 0, msg=p_cal.stdout + p_cal.stderr)
            self.assertIn("status: T092_CALIB_PASS", p_cal.stdout)

            # 3) CLI screen (mix + mock-solver + concurrency)
            rec_path = root / "train_records.jsonl"
            rec_path.write_text(
                json.dumps({
                    "source_id": "s1", "variant_id": "v1", "origin": "self_generated", "ladder_rank": 0,
                    "example": GOOD_EX, "example_solution": GOOD_EX_SOL,
                    "homework": "CHANGED_KEY Add folders relation and solve system.", "homework_solution": "", "homework_answer": "5",
                }) + "\n",
                encoding="utf-8",
            )
            p_scr = subprocess.run(
                [
                    sys.executable, "-B", "-m", "t092_homework_screen.t092_cli", "screen",
                    "--split", "train",
                    "--records", str(rec_path),
                    "--run-dir", str(root / "scr"),
                    "--calib-lock", str(cal_dir / "calib_lock.json"),
                    "--mock-mode", "screen_mix",
                    "--mock-solver", "verified",
                    "--allow-empty-exclude",
                    "--allow-mock-calib",
                    "--concurrency", "2",
                    "--vote-concurrency", "2",
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_scr.returncode, 0, msg=p_scr.stdout + p_scr.stderr)
            self.assertIn("status: T092_SCREEN_TRAIN_DONE", p_scr.stdout)
            self.assertIn("kept_c: 1", p_scr.stdout)

            # 4) CLI test-tag hard blocked
            p_tst = subprocess.run(
                [sys.executable, "-B", "-m", "t092_homework_screen.t092_cli", "test-tag"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_tst.returncode, 4)
            self.assertIn("T092_TEST_ACCESS_BLOCKED", p_tst.stdout)

    def test_v6_resume_rechecks_exclude_and_row_index_dedup_and_batch_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            author = _make_author_pairs(4)
            mismatch = build_mismatch_pairs(author, seed=42)
            for mp in mismatch:
                mp["homework"] = "MISMATCH " + mp["homework"]
            cal_dir = root / "cal"
            run_calibration(
                author_pairs=author,
                mismatch_pairs=mismatch,
                judge=JudgeRunner(MockJudgeClient(lambda p, seed=None, i=0: '{"label":"E","failing_step":"diff","copy_works":false}' if "MISMATCH" in p else '{"label":"A","failing_step":"","copy_works":true}')),
                run_dir=cal_dir,
                expected_denom=4,
                min_pass=4,
                is_mock=True,
            )
            recs = [
                {"source_id": "s1", "variant_id": "v1", "origin": "self_generated", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "CHANGED_A first homework text here", "homework_solution": GOOD_EX_SOL, "homework_answer": "4"},
                # Duplicate variant_id on row 1 (MUST mark row 0 kept, row 1 duplicate_dropped!)
                {"source_id": "s1", "variant_id": "v1", "origin": "self_generated", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "CHANGED_A first homework text here", "homework_solution": GOOD_EX_SOL, "homework_answer": "4"},
                {"source_id": "s_later_excl", "variant_id": "v2", "origin": "self_generated", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "CHANGED_B second homework text here", "homework_solution": GOOD_EX_SOL, "homework_answer": "6"},
            ]
            c_judge = JudgeRunner(MockJudgeClient(lambda p, seed=None, i=0: '{"label":"C","failing_step":"new step","copy_works":false}'))
            sdir = root / "scr"
            r1 = run_screening(
                split="train", records=recs, judge=c_judge, run_dir=sdir,
                calib_lock_path=cal_dir / "calib_lock.json", exclude_sids=set(), is_mock=True,
            )
            self.assertEqual(r1["kept_c_dedup"], 2)  # s1/v1 (kept once) + s_later_excl/v2
            self.assertEqual(r1["duplicate_kept_deduped"], 1)
            ledger_rows = [json.loads(ln) for ln in (sdir / "screen_train_per_item_ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(ledger_rows[0]["dedup_status"], "kept")
            self.assertEqual(ledger_rows[1]["dedup_status"], "duplicate_dropped")
            self.assertEqual(ledger_rows[1]["duplicate_reason"], "duplicate_variant_id")

            # Inbox #17: resume with NEW exclude_sids MUST override checkpointed s_later_excl!
            r2 = run_screening(
                split="train", records=recs, judge=c_judge, run_dir=sdir,
                calib_lock_path=cal_dir / "calib_lock.json", exclude_sids={"s_later_excl"}, resume=True, is_mock=True,
            )
            self.assertEqual(r2["run_batch_id"], r1["run_batch_id"])
            self.assertEqual(r2["outcomes"]["excluded_overlap_sids"], 1)
            self.assertEqual(r2["kept_c_dedup"], 1)

            # Missing source_id/variant_id MUST fail loudly (never fabricate v0!)
            with self.assertRaises(SecurityBoundaryError):
                run_screening(
                    split="train",
                    records=[{"source_id": "s1", "variant_id": "", "origin": "self_generated", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "homework": "hw", "homework_solution": GOOD_EX_SOL}],
                    judge=c_judge, run_dir=root / "scr_bad_vid", calib_lock_path=cal_dir / "calib_lock.json", is_mock=True,
                )

            # Inbox #18: export_j002_manifest rejects batch_id mismatch & duplicate source_id rows!
            bad_batch_man = root / "bad_batch.jsonl"
            bad_batch_man.write_text(json.dumps({"run_batch_id": "deadbeef", "split": "train", "source_id": "s1", "qualified": [{"variant_id": "v1", "label": "C"}]}) + "\n", encoding="utf-8")
            with self.assertRaises(SecurityBoundaryError):
                export_j002_manifest(split="train", screen_manifest_path=bad_batch_man, screen_summary_path=sdir / "screen_train_summary.json", records=recs, out_jsonl_path=root / "x1.jsonl", enforce_min_threshold=False)
            dup_sid_man = root / "dup_sid.jsonl"
            dup_sid_man.write_text(
                json.dumps({"run_batch_id": r2["run_batch_id"], "split": "train", "source_id": "s1", "qualified": []}) + "\n"
                + json.dumps({"run_batch_id": r2["run_batch_id"], "split": "train", "source_id": "s1", "qualified": []}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SecurityBoundaryError):
                export_j002_manifest(split="train", screen_manifest_path=dup_sid_man, screen_summary_path=sdir / "screen_train_summary.json", records=recs, out_jsonl_path=root / "x2.jsonl", enforce_min_threshold=False)

    def test_v6_main_thread_verify_and_batch_resume_and_hw_gen_and_table1_ledger(self) -> None:
        import threading
        from t092_homework_screen.t092_hw_gen import run_supplement_hw_generation
        from t092_homework_screen.t092_supplement import (
            attach_solved_solutions,
            build_priority_slice_288,
            render_table1_from_ledgers,
            run_batch_solve,
        )
        main_tid = threading.get_ident()
        seen_verify_tids = []

        def _strict_main_verify(sol: str, gold: str) -> bool:
            tid = threading.get_ident()
            seen_verify_tids.append(tid)
            if tid != main_tid:
                raise RuntimeError("signal only works in main thread")
            if "BOOM_ERR" in sol:
                raise TimeoutError("sympy_crash")
            return f"\\boxed{{{gold}}}" in sol

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_p = root / "queue.jsonl"
            q_p.write_text(
                "\n".join(json.dumps(x) for x in [
                    {"task_key": "k_ok", "kind": "dev_author_hw", "problem": "P_OK", "answer": "5"},
                    {"task_key": "k_wrong", "kind": "dev_self_hw", "problem": "P_WRONG", "answer": "6"},
                    {"task_key": "k_err", "kind": "train_self_hw", "problem": "P_ERR", "answer": "7"},
                    {"task_key": "k_fail", "kind": "train_self_hw", "problem": "P_FAIL", "answer": "8"},
                ]) + "\n",
                encoding="utf-8",
            )
            solved_p = root / "solved.jsonl"
            # Seed stale out-of-queue key + retryable solver_failed key!
            solved_p.write_text(
                json.dumps({"task_key": "OLD_OUT_OF_QUEUE", "kind": "old", "status": "verified", "verified": True, "solution": GOOD_EX_SOL, "calls": 1, "tech_failures": 0}) + "\n"
                + json.dumps({"task_key": "k_fail", "kind": "train_self_hw", "status": "solver_failed", "verified": False, "solution": "", "calls": 1, "tech_failures": 1}) + "\n",
                encoding="utf-8",
            )
            def _solver(p: str) -> str:
                if "P_OK" in p:
                    return "Step 1: Solve neatly. Step 2: Conclude. Final answer: \\boxed{5}."
                if "P_WRONG" in p:
                    return "Step 1: Compute wrongly. Step 2: Conclude. Final answer: \\boxed{99}."
                if "P_ERR" in p:
                    return "Step 1: Crash verifier. Step 2: Conclude. Final answer: \\boxed{BOOM_ERR}."
                return "Step 1: Retry succeeded. Step 2: Conclude. Final answer: \\boxed{8}."

            bs = run_batch_solve(
                queue_path=q_p, out_path=solved_p, summary_path=root / "bs.json",
                solver_fn=_solver, verify_fn=_strict_main_verify, concurrency=4, resume=True,
            )
            # ALL verify calls ran strictly on main thread! (k_ok, k_wrong, k_err, retried k_fail = 4)
            self.assertTrue(len(seen_verify_tids) == 4 and all(t == main_tid for t in seen_verify_tids))
            self.assertEqual(bs["skipped_out_of_queue_old_keys"], 1)
            self.assertEqual(bs["retried_error_keys_count"], 1)
            self.assertEqual(bs["processed_in_queue"], 4)
            self.assertEqual(bs["verified_total"], 2)  # k_ok + retried k_fail!
            self.assertEqual(bs["unverified_math_mismatch"], 1)  # k_wrong
            self.assertEqual(bs["verifier_error_count"], 1)  # k_err
            self.assertEqual(bs["failures"], 1)  # ONLY k_err (not k_wrong!)
            self.assertTrue(bs["complete_reconciled"])

            # Inbox #21: attach_solved_solutions rejects incomplete queue when require_complete_queue=True
            incomplete_base = root / "inc_base.jsonl"
            incomplete_base.write_text(
                json.dumps({"source_id": "t1", "example_solution_key": "k_ok", "homework_solution_key": "k_missing"}) + "\n"
                + json.dumps({"source_id": "t1", "example_solution_key": "k_ok", "homework_solution_key": "k_ok"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                attach_solved_solutions(in_jsonl=incomplete_base, solved_jsonl=solved_p, out_jsonl=root / "att_bad.jsonl", queue_path=q_p, solve_summary_path=root / "bs.json", require_complete_queue=True)
            ok_base = root / "ok_base.jsonl"
            ok_base.write_text(
                json.dumps({"source_id": "t1", "example_solution_key": "k_ok", "homework_solution_key": "k_ok"}) + "\n"
                + json.dumps({"source_id": "t1", "example_solution_key": "k_ok", "homework_solution_key": "k_fail"}) + "\n",
                encoding="utf-8",
            )
            att = attach_solved_solutions(in_jsonl=ok_base, solved_jsonl=solved_p, out_jsonl=root / "att_ok.jsonl", queue_path=q_p, solve_summary_path=root / "bs.json", require_complete_queue=True)
            self.assertEqual(att["attached_example_sol_rows"], 2)
            self.assertEqual(att["attached_example_sol_unique_keys"], 1)

            # Supplement homework generation (Inbox #16 + #20 main-thread verify)
            seen_verify_tids.clear()
            hg = run_supplement_hw_generation(
                targets=[{"source_id": "t1", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "existing_homework": "Old hw text about apples.", "difficulty": "medium"}],
                drafter_fn=lambda _p: "[PROBLEM]\nA chemist mixes three solutions of completely different ratios and reverses the final concentration equation to find volume x.\n[ANSWER]\n\\boxed{12}",
                solver_fn=lambda _p: "Step 1: Set mass balance for three solutions. Step 2: Solve for x. Final answer: \\boxed{12}.",
                out_jsonl_path=root / "supp_hw.jsonl",
                summary_path=root / "supp_hw_sum.json",
                verify_fn=_strict_main_verify,
                candidates_per_problem=2,
                concurrency=2,
            )
            self.assertEqual(hg["new_verified"], 2)
            self.assertTrue(all(t == main_tid for t in seen_verify_tids))
            supp_row = json.loads((root / "supp_hw.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(supp_row["origin"], "supplement_self_generated")
            self.assertEqual(supp_row["difficulty"], "unmeasured")
            self.assertEqual(supp_row["parent_difficulty"], "medium")

            # Table 1 from per-item ledgers (Inbox #18 + #19 + #23)
            dl = root / "dev_l.jsonl"
            tl = root / "tr_l.jsonl"
            sl = root / "supp_l.jsonl"
            dl.write_text(json.dumps({"run_batch_id": "b_dev", "source_id": "d1", "variant_id": "dv1", "origin": "self_generated", "outcome": "C", "dedup_status": "kept"}) + "\n", encoding="utf-8")
            tl.write_text(
                json.dumps({"run_batch_id": "b_tr1", "source_id": "t1", "variant_id": "v1", "origin": "self_generated", "outcome": "C", "dedup_status": "kept"}) + "\n"
                + json.dumps({"run_batch_id": "b_tr1", "source_id": "t1", "variant_id": "v1", "origin": "self_generated", "outcome": "C", "dedup_status": "duplicate_dropped"}) + "\n",
                encoding="utf-8",
            )
            sl.write_text(json.dumps({"run_batch_id": "b_tr2", "source_id": "t1", "variant_id": "v2", "origin": "supplement_self_generated", "outcome": "D", "dedup_status": "kept"}) + "\n", encoding="utf-8")
            md = render_table1_from_ledgers(
                calib_summary={"calib_passed": True, "calib_denom": 94, "author_ab": 90, "mismatch_e": 91},
                dev_ledger_path=dl, train_ledger_path=tl, supp_train_ledger_path=sl, t065_ref_sids={"t1"},
            )
            self.assertIn("训练集补出新作业", md)
            self.assertIn("够两道：1 题", md)
            self.assertIn("94 道自建作业与 2 道原论文作业", md)
            self.assertNotIn("T-065", md)

            # Inbox #22 priority slice
            pdir = root / "prep"
            pdir.mkdir()
            (pdir / "dev94_ids.jsonl").write_text(json.dumps({"source_id": "d1"}) + "\n", encoding="utf-8")
            (pdir / "dev_author_94_base.jsonl").write_text(json.dumps({"source_id": "d1", "homework_solution_key": "k_auth"}) + "\n", encoding="utf-8")
            (pdir / "dev_records_base.jsonl").write_text(json.dumps({"source_id": "d1", "homework_solution_key": "k_d"}) + "\n", encoding="utf-8")
            (pdir / "train_records_base.jsonl").write_text(
                json.dumps({"source_id": "t_ver", "origin": "self_generated", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "hw1", "homework_solution_key": "k_tv"}) + "\n"
                + json.dumps({"source_id": "t_other", "origin": "self_generated", "example": GOOD_EX, "example_solution": "", "example_answer": "5", "homework": "hw2", "example_solution_key": "k_tex", "homework_solution_key": "k_to"}) + "\n",
                encoding="utf-8",
            )
            (pdir / "solve_queue.jsonl").write_text(
                "\n".join(json.dumps(x) for x in [
                    {"task_key": "k_auth", "kind": "dev_author_hw", "problem": "p", "answer": "1"},
                    {"task_key": "k_d", "kind": "dev_self_hw", "problem": "p", "answer": "1"},
                    {"task_key": "k_tv", "kind": "train_self_hw", "problem": "p", "answer": "1"},
                    {"task_key": "k_tex", "kind": "train_ex", "problem": "p", "answer": "1"},
                    {"task_key": "k_to", "kind": "train_self_hw", "problem": "p", "answer": "1"},
                ]) + "\n",
                encoding="utf-8",
            )
            t65 = root / "t65.jsonl"
            t65.write_text(json.dumps({"source_id": "t_ver", "verified": True, "ref_solution": GOOD_EX_SOL, "source_answer": "5"}) + "\n", encoding="utf-8")
            pr = build_priority_slice_288(prep_dir=pdir, t065_ref_path=t65, out_dir=root / "p288")
            self.assertEqual(pr["prio_queue_total"], 3)  # excludes k_tex & k_to!
            self.assertEqual(pr["supp_hw_targets_288"], 1)

    def test_v7_inbox23_table1_and_export_strictness(self) -> None:
        from t092_homework_screen.t092_supplement import render_table1_from_ledgers
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            calib = {"calib_passed": True, "calib_denom": 94, "author_ab": 90, "mismatch_e": 90}
            dl = root / "dev.jsonl"
            dl.write_text(json.dumps({"run_batch_id": "bdev", "source_id": "d1", "variant_id": "dv1", "origin": "self_generated", "outcome": "C", "dedup_status": "kept"}) + "\n", encoding="utf-8")
            tl1 = root / "tr1.jsonl"
            tl2_overlap = root / "tr2_ov.jsonl"
            tl1.write_text(json.dumps({"run_batch_id": "btr1", "source_id": "t1", "variant_id": "v1", "origin": "self_generated", "outcome": "C", "dedup_status": "kept"}) + "\n", encoding="utf-8")
            tl2_overlap.write_text(json.dumps({"run_batch_id": "btr1", "source_id": "t1", "variant_id": "v1", "origin": "self_generated", "outcome": "C", "dedup_status": "kept"}) + "\n", encoding="utf-8")

            # 1) Overlapping run_batch_id refused!
            with self.assertRaises(ValueError):
                render_table1_from_ledgers(calib_summary=calib, dev_ledger_path=dl, train_ledger_path=tl1, supp_train_ledger_path=tl2_overlap)

            # 2) Empty/na dedup_status on C/D refused!
            tl_na = root / "tr_na.jsonl"
            tl_na.write_text(json.dumps({"run_batch_id": "bna", "source_id": "t1", "variant_id": "v1", "origin": "self_generated", "outcome": "C", "dedup_status": "na"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                render_table1_from_ledgers(calib_summary=calib, dev_ledger_path=dl, train_ledger_path=tl_na)

            # 3) Same normalized text under DIFFERENT variant_ids across ledgers deduped to 1 (NOT 2!)
            tl_s = root / "tr_s.jsonl"
            tl_s.write_text(json.dumps({"run_batch_id": "btr2", "source_id": "t1", "variant_id": "v2_diff_id", "origin": "supplement_self_generated", "outcome": "D", "dedup_status": "kept"}) + "\n", encoding="utf-8")
            rec_file = root / "recs.jsonl"
            rec_file.write_text(
                json.dumps({"source_id": "t1", "variant_id": "v1", "homework": "Same  Homework  Text!"}) + "\n"
                + json.dumps({"source_id": "t1", "variant_id": "v2_diff_id", "homework": "same homework text!"}) + "\n",
                encoding="utf-8",
            )
            md = render_table1_from_ledgers(
                calib_summary=calib, dev_ledger_path=dl, train_ledger_path=tl1,
                supp_train_ledger_path=tl_s, train_records_paths=[rec_file],
            )
            self.assertIn("训练集去重后合计", md)
            self.assertIn("够两道：0 题", md)  # same text -> NOT counted as 2!

            # 4) export_j002_manifest rejects missing run_batch_id, conflicting duplicate keys, and manifest-ledger mismatch!
            man = root / "man.jsonl"
            man.write_text(json.dumps({"split": "train", "source_id": "t1", "qualified": [{"variant_id": "v1", "label": "C"}]}) + "\n", encoding="utf-8")
            sum_ok = root / "sum.json"
            sum_ok.write_text(json.dumps({"run_batch_id": "b1", "split": "train", "partial": False, "reconcile_ok": True, "processed_records": 1, "total_records": 1, "failures": 0}), encoding="utf-8")
            with self.assertRaises(SecurityBoundaryError):
                export_j002_manifest(split="train", screen_manifest_path=man, screen_summary_path=sum_ok, records=[{"source_id": "t1", "variant_id": "v1", "origin": "self_generated", "example": GOOD_EX, "example_answer": "5", "homework": "hw1", "homework_answer": "4"}], out_jsonl_path=root / "o1.jsonl", enforce_min_threshold=False)

            man_ok = root / "man_ok.jsonl"
            man_ok.write_text(json.dumps({"run_batch_id": "b1", "split": "train", "source_id": "t1", "qualified": [{"variant_id": "v1", "label": "C"}]}) + "\n", encoding="utf-8")
            conflict_recs = [
                {"source_id": "t1", "variant_id": "v1", "origin": "self_generated", "example": GOOD_EX, "example_answer": "5", "homework": "hw version A", "homework_answer": "4"},
                {"source_id": "t1", "variant_id": "v1", "origin": "self_generated", "example": GOOD_EX, "example_answer": "5", "homework": "hw version B", "homework_answer": "4"},
            ]
            with self.assertRaises(SecurityBoundaryError):
                export_j002_manifest(split="train", screen_manifest_path=man_ok, screen_summary_path=sum_ok, records=conflict_recs, out_jsonl_path=root / "o2.jsonl", enforce_min_threshold=False)

            bad_led = root / "bad_led.jsonl"
            bad_led.write_text(json.dumps({"run_batch_id": "b1", "source_id": "t1", "variant_id": "v1", "origin": "self_generated", "outcome": "D", "dedup_status": "kept"}) + "\n", encoding="utf-8")
            with self.assertRaises(SecurityBoundaryError):
                export_j002_manifest(
                    split="train", screen_manifest_path=man_ok, screen_summary_path=sum_ok, screen_ledger_path=bad_led,
                    records=[{"source_id": "t1", "variant_id": "v1", "origin": "self_generated", "example": GOOD_EX, "example_answer": "5", "homework": "hw1", "homework_answer": "4"}],
                    out_jsonl_path=root / "o3.jsonl", enforce_min_threshold=False,
                )

            # 5) Inbox #24: parse_empty separated from unverified_math_mismatch; attach requires both queue+summary & non-empty batch id!
            from t092_homework_screen.t092_client import verify_solution_on_main_thread
            from t092_homework_screen.t092_supplement import attach_solved_solutions
            pe = verify_solution_on_main_thread(
                solution="Step 1: Solve carefully. Step 2: Conclude. Final answer: \\boxed{foo}.",
                known_answer="bar",
                verify_fn=lambda _s, _g: "parse_empty",
            )
            self.assertEqual(pe["status"], "parse_empty")
            self.assertEqual(pe["tech_failures"], 0)
            with self.assertRaises(RuntimeError):
                attach_solved_solutions(
                    in_jsonl=rec_file, solved_jsonl=rec_file, out_jsonl=root / "att_miss_args.jsonl",
                    require_complete_queue=True,
                )
            no_bid_sum = root / "nobid_sum.json"
            no_bid_sum.write_text(json.dumps({"complete_reconciled": True}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                attach_solved_solutions(
                    in_jsonl=rec_file, solved_jsonl=rec_file, out_jsonl=root / "att_nobid.jsonl",
                    queue_path=rec_file, solve_summary_path=no_bid_sum, require_complete_queue=True,
                )

            # 6) Inbox #27: mixed batch ids in single ledger refused; status<->verified mismatch refused; reverse kept ledger->manifest check!
            mixed_led = root / "mixed_led.jsonl"
            mixed_led.write_text(
                json.dumps({"run_batch_id": "bx1", "source_id": "t1", "variant_id": "v1", "origin": "self_generated", "outcome": "C", "dedup_status": "kept"}) + "\n"
                + json.dumps({"run_batch_id": "bx2", "source_id": "t1", "variant_id": "v2", "origin": "self_generated", "outcome": "D", "dedup_status": "kept"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                render_table1_from_ledgers(calib_summary=calib, dev_ledger_path=dl, train_ledger_path=mixed_led)

            bad_ver = root / "bad_ver.jsonl"
            bad_ver.write_text(json.dumps({"solve_batch_id": "bv1", "task_key": "k1", "status": "unverified", "verified": True, "solution": GOOD_EX_SOL}) + "\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                attach_solved_solutions(in_jsonl=rec_file, solved_jsonl=bad_ver, out_jsonl=root / "att_bv.jsonl")

            rev_led = root / "rev_led.jsonl"
            rev_led.write_text(
                json.dumps({"run_batch_id": "b1", "source_id": "t1", "variant_id": "v1", "origin": "self_generated", "outcome": "C", "dedup_status": "kept"}) + "\n"
                + json.dumps({"run_batch_id": "b1", "source_id": "t1", "variant_id": "v_missing_in_man", "origin": "self_generated", "outcome": "D", "dedup_status": "kept"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SecurityBoundaryError):
                export_j002_manifest(
                    split="train", screen_manifest_path=man_ok, screen_summary_path=sum_ok, screen_ledger_path=rev_led,
                    records=[{"source_id": "t1", "variant_id": "v1", "origin": "self_generated", "example": GOOD_EX, "example_answer": "5", "homework": "hw1", "homework_answer": "4"}],
                    out_jsonl_path=root / "o4.jsonl", enforce_min_threshold=False,
                )

    def test_v10_inbox30_c_only_fallback_and_stop_gate(self) -> None:
        from t092_homework_screen.t092_supplement import render_table1_from_ledgers
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            recs = [
                {"source_id": "t1", "variant_id": "vc", "origin": "self_generated", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "CHANGED_KEY hw C", "homework_solution": GOOD_EX_SOL, "homework_answer": "4"},
                {"source_id": "t1", "variant_id": "vd", "origin": "self_generated", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "DIFF_METHOD hw D", "homework_solution": GOOD_EX_SOL, "homework_answer": "6"},
            ]
            cd_judge = JudgeRunner(MockJudgeClient(
                lambda p, seed=None, i=0: '{"label":"D","failing_step":"diff method","copy_works":false}' if "DIFF_METHOD" in p else '{"label":"C","failing_step":"changed step","copy_works":false}'
            ))
            # 1) C-only fallback lock (author>=85, mismatch_e<85, mismatch_c=3<=5, passed=False!)
            fb_lock = root / "fb_lock.json"
            fb_lock.write_text(json.dumps({
                "passed": False, "is_mock": True, "is_smoke": False, "prompt_version": "v1",
                "expected_denom": 94, "min_pass": 85, "author_ab": 86, "mismatch_e": 78, "mismatch_c": 3,
                "fallback_decision": "c_only_fallback", "allowed_keep_labels": ["C"],
            }), encoding="utf-8")
            # Without --allow-c-only-fallback -> BLOCKED!
            with self.assertRaises(SecurityBoundaryError):
                run_screening(split="train", records=recs, judge=cd_judge, run_dir=root / "s_blk", calib_lock_path=fb_lock, prompt_version="v1", is_mock=True)
            # With --allow-c-only-fallback -> keeps ONLY C, drops D, calib_dual_passed stays False!
            s_dir = root / "s_conly"
            res = run_screening(split="train", records=recs, judge=cd_judge, run_dir=s_dir, calib_lock_path=fb_lock, prompt_version="v1", is_mock=True, allow_c_only_fallback=True)
            self.assertFalse(res["calib_dual_passed"])
            self.assertEqual(res["keep_labels_policy"], "C_only_fallback")
            self.assertEqual(res["kept_c_dedup"], 1)
            self.assertEqual(res["kept_d_dedup"], 0)
            self.assertEqual(res["outcomes"]["D"], 1)
            # Manifest has NO D!
            man_rows = [json.loads(l) for l in (s_dir / "screen_train_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([q["label"] for r in man_rows for q in r["qualified"]], ["C"])
            # Table 1 in c_only mode notes fallback reason cleanly and counts only C!
            dl = root / "dl.jsonl"
            dl.write_text(json.dumps({"run_batch_id": "bd", "source_id": "d1", "variant_id": "dv1", "origin": "self_generated", "outcome": "C", "dedup_status": "kept"}) + "\n", encoding="utf-8")
            md = render_table1_from_ledgers(
                calib_summary={"calib_passed": False, "calib_denom": 94, "author_ab": 86, "mismatch_e": 78, "mismatch_c": 3},
                dev_ledger_path=dl, train_ledger_path=s_dir / "screen_train_per_item_ledger.jsonl",
                calib_rev0_summary={"author_ab": 86, "mismatch_e": 73, "author_dist": {"A": 82, "B": 4}, "mismatch_dist": {"C": 3, "D": 12, "E": 73}},
                c_only_policy=True,
            )
            self.assertIn("错配未达线，因此只收关键步骤变的作业", md)
            self.assertIn("首轮校准", md)
            # Export refuses smuggled D row under C_only_fallback policy!
            smug_man = root / "smug_man.jsonl"
            smug_man.write_text(json.dumps({"run_batch_id": res["run_batch_id"], "split": "train", "source_id": "t1", "qualified": [{"variant_id": "vd", "label": "D"}]}) + "\n", encoding="utf-8")
            with self.assertRaises(SecurityBoundaryError):
                export_j002_manifest(split="train", screen_manifest_path=smug_man, screen_summary_path=s_dir / "screen_train_summary.json", records=recs, out_jsonl_path=root / "smug_out.jsonl", enforce_min_threshold=False)

            # 2) STOP branch (mismatch_c > 5 OR author_ab < 85) BLOCKED even WITH allow_c_only_fallback!
            stop_lock = root / "stop_lock.json"
            stop_lock.write_text(json.dumps({
                "passed": False, "is_mock": True, "is_smoke": False, "prompt_version": "v1",
                "expected_denom": 94, "min_pass": 85, "author_ab": 86, "mismatch_e": 70, "mismatch_c": 6,
                "fallback_decision": "c_only_fallback", "allowed_keep_labels": ["C"],
            }), encoding="utf-8")
            with self.assertRaises(SecurityBoundaryError):
                run_screening(split="train", records=recs, judge=cd_judge, run_dir=root / "s_stop", calib_lock_path=stop_lock, prompt_version="v1", is_mock=True, allow_c_only_fallback=True)

            # 3) Inbox #31 owner rule: author>=85 & mismatch>=70 -> keeps C+D under CD_relaxed_mismatch_70 (dual 85 stays False!)
            r31_lock = root / "r31_lock.json"
            r31_lock.write_text(json.dumps({
                "passed": False, "is_mock": True, "is_smoke": False, "prompt_version": "v1",
                "expected_denom": 94, "min_pass": 85, "author_ab": 86, "mismatch_e": 73, "mismatch_c": 3,
            }), encoding="utf-8")
            r31_res = run_screening(split="train", records=recs, judge=cd_judge, run_dir=root / "s_r31", calib_lock_path=r31_lock, prompt_version="v1", is_mock=True, allow_relaxed_mismatch_70=True)
            self.assertFalse(r31_res["calib_dual_passed"])
            self.assertEqual(r31_res["keep_labels_policy"], "CD_relaxed_mismatch_70")
            self.assertEqual(r31_res["kept_c_dedup"], 1)
            self.assertEqual(r31_res["kept_d_dedup"], 1)
            # Author < 85 STILL blocked even with allow_relaxed_mismatch_70=True!
            bad_auth_lock = root / "bad_auth_lock.json"
            bad_auth_lock.write_text(json.dumps({
                "passed": False, "is_mock": True, "is_smoke": False, "prompt_version": "v1",
                "expected_denom": 94, "min_pass": 85, "author_ab": 84, "mismatch_e": 90, "mismatch_c": 0,
            }), encoding="utf-8")
            with self.assertRaises(SecurityBoundaryError):
                run_screening(split="train", records=recs, judge=cd_judge, run_dir=root / "s_bad_auth", calib_lock_path=bad_auth_lock, prompt_version="v1", is_mock=True, allow_relaxed_mismatch_70=True)


if __name__ == "__main__":
    unittest.main()
