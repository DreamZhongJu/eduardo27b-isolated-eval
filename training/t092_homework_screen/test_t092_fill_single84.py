"""Comprehensive synthetic CPU + dual-mock-HTTP tests for `t092_fill_single84.py` (Inbox #52)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from t092_homework_screen.t092_core import SecurityBoundaryError
from t092_homework_screen.t092_fill_single84 import run_fill_single84

GOOD_EX = "A store sells pens for 3 dollars each and notebooks for 5 dollars each. Total 12 items cost 46 dollars. How many notebooks?"
GOOD_EX_SOL = "Step 1: Let x be pens and y be notebooks. Step 2: x + y = 12 and 3x + 5y = 46. Step 3: Subtracting 3x+3y=36 gives 2y=10 so y=5. Answer: \\boxed{5}."
GOOD_HW_SOL = "Step 1: Set up the reversed equation cleanly. Step 2: Solve for the unknown value carefully. Answer: \\boxed{7}."

LOCKED_V1_TPL = (
    "Compare example and homework.\n"
    "[EXAMPLE] {example}\n"
    "[EXAMPLE SOLUTION] {example_solution}\n"
    "[HOMEWORK] {homework}\n"
    "[HOMEWORK SOLUTION] {homework_solution}\n"
)


def _write_jl(path: Path, rows: list) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def _make_calib_dir(root: Path) -> Path:
    cdir = root / "calib"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "calib_prompt_frozen.txt").write_text(LOCKED_V1_TPL, encoding="utf-8")
    (cdir / "calib_lock.json").write_text(json.dumps({
        "passed": True, "is_mock": False, "is_smoke": False,
        "prompt_version": "v1", "prompt_snapshot_file": "calib_prompt_frozen.txt",
        "expected_denom": 94, "min_pass": 85, "author_ab": 86, "mismatch_e": 88,
    }), encoding="utf-8")
    return cdir


def _single_row(sid: str, bid: str = "2c8d82b4ae574b24") -> dict:
    return {
        "run_batch_id": bid,
        "source_id": sid,
        "split": "train",
        "source_problem": GOOD_EX,
        "source_answer": "5",
        "source_solution": GOOD_EX_SOL,
        "homeworks": [{
            "homework_id": f"slot1_{sid}",
            "problem": f"Existing qualified far homework for {sid} about crates and shipping weights.",
            "solution": GOOD_HW_SOL,
            "answer": "7",
            "grade_label": "C",
            "source_type": "self_built",
            "origin": "self_generated",
            "is_old_reused": True,
            "slot_role": "single_hw_only",
        }],
    }


def _two_row(sid: str, bid: str = "2c8d82b4ae574b24") -> dict:
    return {
        "run_batch_id": bid,
        "source_id": sid,
        "split": "train",
        "source_problem": GOOD_EX,
        "source_answer": "5",
        "source_solution": GOOD_EX_SOL,
        "homeworks": [
            {"homework_id": f"orig1_{sid}", "problem": f"Orig 1 for {sid}", "solution": GOOD_HW_SOL, "answer": "7", "grade_label": "C", "source_type": "self_built", "origin": "self_generated"},
            {"homework_id": f"orig2_{sid}", "problem": f"Orig 2 for {sid}", "solution": GOOD_HW_SOL, "answer": "7", "grade_label": "D", "source_type": "self_built", "origin": "supplement_self_generated"},
        ],
    }


class TestT092FillSingle84(unittest.TestCase):
    def test_two_rounds_band_fallbacks_deterministic_lock_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib_dir(root)
            existing_two = _write_jl(root / "two.jsonl", [_two_row("p_orig")])
            singles = _write_jl(root / "single.jsonl", [_single_row("s1"), _single_row("s2"), _single_row("s3")])
            # s1: valid our_student_16 (2/16 -> 0-4 short,short)
            # s2: INCOMPLETE our_student_16 -> must fall back to paper_public_16 (14/16 -> 12-16 long,long)!
            # s3: missing both -> default 5-11 (short,long)
            our16 = _write_jl(root / "our16.jsonl", [
                {"source_id": "s1", "selection": {"incomplete_or_failed": False, "unknown_count": 0, "tech_fail_count": 0, "correct_count": 2},
                 "attempts": [{"status": "ok", "is_correct": i < 2} for i in range(16)]},
                {"source_id": "s2", "selection": {"incomplete_or_failed": True, "unknown_count": 1, "tech_fail_count": 0, "correct_count": 1},
                 "attempts": [{"status": "ok", "is_correct": i < 1} for i in range(16)]},
            ])
            paper16 = _write_jl(root / "paper16.jsonl", [{"source_id": "s2", "old_pre_solve": 14 / 16}])

            seen_draft_calls = {"n": 0, "s1_len": [], "s2_len": [], "s3_len": []}
            def _draft_fn(prompt: str, *, seed=None) -> str:
                seen_draft_calls["n"] += 1
                is_chain = "LENGTH for this chain:" in prompt
                # Determine which sid
                if "LENGTH for this chain:" in prompt:
                    ln = "short" if "LENGTH for this chain: short" in prompt else "long"
                    rt = "new_task" if "ROUTE for this chain: new_task" in prompt else "reverse_or_represent"
                    # s3 fails round 1 so Round 2 triggers on s3 ONLY!
                    if f"target" not in prompt and seed is not None:
                        pass
                    chain_tag = f"{ln}_{rt}_{seed}"
                    if "s2" in prompt:
                        seen_draft_calls["s2_len"].append(ln)
                    return json.dumps({
                        "status": "ok", "core_concept": "linear constraint", "example_key_steps": ["eq"],
                        "new_task": "new task", "where_copying_fails": "step 1 breaks", "length": ln,
                        "chain": [
                            {"depth": 1, "problem": f"Chain item 1 {chain_tag} with modular remainder.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 2, "problem": f"Chain item 2 {chain_tag} reversing target value.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 3, "problem": f"Chain item 3 {chain_tag} adding parity case check.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                        ], "reason": "ok",
                    })
                # v1 single draft: emit valid ok JSON with unique tag
                return json.dumps({
                    "status": "ok", "core_concept": "linear constraint", "example_key_steps": ["eq"],
                    "changed_step": "reverse", "where_copying_fails": "step 2 fails",
                    "problem": f"V1 new problem seed_{seed} with changed step condition.",
                    "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                })

            # In round 1: s1 gets C on v1 (locks slot 2 from v1!); s2 gets A on v1 & C on v2 (locks slot 2 from v2!);
            # s3 gets A on all v1/v2 in round 1 -> stays single -> Round 2 runs on s3 ONLY and passes C!
            def _judge_fn(prompt: str, *, seed=None) -> str:
                if "seed_50000" in prompt or "seed_60000" in prompt or "seed_60031" in prompt:
                    return 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'
                if "seed_6" in prompt and "V1 new problem" in prompt:
                    return 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'
                if "long_new_task" in prompt or "long_reverse" in prompt:
                    return 'Ok.\n{"label":"D","failing_step":"different method","copy_works":false}'
                if "short_new_task" in prompt and "seed_50" not in prompt:
                    return 'Ok.\n{"label":"C","failing_step":"new step","copy_works":false}'
                return 'Swap.\n{"label":"A","failing_step":"","copy_works":true}'

            # Track exact round/sid by overriding draft_fn to embed round marker from target
            draft_counter = {"v1_s": {}}
            def _draft_tagged(prompt: str, *, seed=None) -> str:
                if "LENGTH for this chain:" in prompt:
                    ln = "short" if "LENGTH for this chain: short" in prompt else "long"
                    rt = "new_task" if "ROUTE for this chain: new_task" in prompt else "reverse_or_represent"
                    is_r2 = (seed or 0) >= 70000
                    # Identify s1/s2/s3 by draft_order_idx: 0..7=s1, 8..15=s2, 16..23=s3 (r1); 0..7=s3 (r2)
                    idx = ((int(seed or 0) - (70000 if is_r2 else 60000)) // 31)
                    tag = f"r{2 if is_r2 else 1}_{ln}_{rt}_{idx}"
                    if not is_r2 and idx in (6, 7):
                        seen_draft_calls["s1_len"].append(ln)
                    elif not is_r2 and idx in (14, 15):
                        seen_draft_calls["s2_len"].append(ln)
                    elif not is_r2 and idx in (22, 23):
                        seen_draft_calls["s3_len"].append(ln)
                    return json.dumps({
                        "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"],
                        "new_task": "task", "where_copying_fails": "step 1", "length": ln,
                        "chain": [
                            {"depth": 1, "problem": f"TAG_{tag}_d1 unique chain task one.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 2, "problem": f"TAG_{tag}_d2 unique chain task two.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 3, "problem": f"TAG_{tag}_d3 unique chain task three.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                        ], "reason": "ok",
                    })
                is_r2 = (seed or 0) >= 70000
                return json.dumps({
                    "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"],
                    "changed_step": "rev", "where_copying_fails": "step 2",
                    "problem": f"TAG_v1_r{2 if is_r2 else 1}_seed{seed} unique single problem.",
                    "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                })

            # Wait: check exact order_idx values! In _plan_round_drafts, order_idx resets per problem (0..7)!
            # So track per-call sequence index directly for s1/s2/s3 deterministically.
            seq_idx = {"r1_chain": 0}
            def _draft_seq(prompt: str, *, seed=None) -> str:
                is_r2 = (seed or 0) >= 70000
                if "LENGTH for this chain:" in prompt:
                    ln = "short" if "LENGTH for this chain: short" in prompt else "long"
                    rt = "new_task" if "ROUTE for this chain: new_task" in prompt else "reverse_or_represent"
                    ci = seq_idx["r1_chain"]
                    seq_idx["r1_chain"] += 1
                    if not is_r2:
                        if ci < 2:
                            seen_draft_calls["s1_len"].append(ln)
                        elif ci < 4:
                            seen_draft_calls["s2_len"].append(ln)
                        else:
                            seen_draft_calls["s3_len"].append(ln)
                    return json.dumps({
                        "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"],
                        "new_task": "task", "where_copying_fails": "step 1", "length": ln,
                        "chain": [
                            {"depth": 1, "problem": f"CHAIN_R{2 if is_r2 else 1}_{ci}_{ln}_{rt}_d1 distinct.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 2, "problem": f"CHAIN_R{2 if is_r2 else 1}_{ci}_{ln}_{rt}_d2 distinct.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 3, "problem": f"CHAIN_R{2 if is_r2 else 1}_{ci}_{ln}_{rt}_d3 distinct.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                        ], "reason": "ok",
                    })
                return json.dumps({
                    "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"],
                    "changed_step": "rev", "where_copying_fails": "step 2",
                    "problem": f"SINGLE_R{2 if is_r2 else 1}_{seed}_{seq_idx['r1_chain']} distinct.",
                    "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                })

            # s1 (r1): SINGLE_R1_..._0 passes C (v1) AND CHAIN_R1_0_short_new_task_d1 passes C (v2) -> BOTH pairable, locks v1!
            # s2 (r1): SINGLE fails A, CHAIN_R1_2_long_new_task_d1 passes D -> v2 ONLY, locks v2!
            # s3 (r1): all fail A -> still single -> Round 2 runs ONLY on s3 and SINGLE_R2 passes C!
            def _judge_det(prompt: str, *, seed=None) -> str:
                if "SINGLE_R1_60000_0" in prompt:
                    return 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'
                if "CHAIN_R1_0_short_new_task_d1" in prompt:
                    return 'Ok.\n{"label":"C","failing_step":"chain step 1","copy_works":false}'
                if "CHAIN_R1_2_long_new_task_d1" in prompt:
                    return 'Ok.\n{"label":"D","failing_step":"diff method","copy_works":false}'
                if "SINGLE_R2_" in prompt:
                    return 'Ok.\n{"label":"C","failing_step":"r2 changed setup","copy_works":false}'
                return 'Swap.\n{"label":"A","failing_step":"","copy_works":true}'

            rdir = root / "fill_run"
            res = run_fill_single84(
                single_hw_path=singles,
                existing_two_hw_path=existing_two,
                calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt",
                exclude_sids={"dev_x"},
                run_dir=rdir,
                draft_fn=_draft_seq,
                solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=_judge_det,
                our_example_attempts_path=our16,
                paper_public_scores_path=paper16,
                verify_fn=lambda s, a: True,
                require_math_verify=False,
                expected_single_count=3,
                expected_existing_two_count=1,
                target_total_paired=4,
                max_rounds=2,
                gen_concurrency=1,
                judge_concurrency=1,
                vote_concurrency=1,
            )
            self.assertEqual(res["rc"], 0)
            self.assertEqual(res["rounds_executed"], 2)
            self.assertEqual(res["total_paired_final"], 4)  # 1 orig + 2 r1 + 1 r2
            self.assertEqual(res["still_single_final"], 0)
            self.assertTrue(res["target_reached_100"])
            self.assertTrue(res["formal_handoff_written"])
            # Exact Inbox #37 chain lengths verified!
            self.assertEqual(seen_draft_calls["s1_len"], ["short", "short"])
            self.assertEqual(seen_draft_calls["s2_len"], ["long", "long"])
            self.assertEqual(seen_draft_calls["s3_len"], ["short", "long"])
            # Band source distributions reported!
            self.assertEqual(res["band_source_distribution"]["missing_default_medium"], 1)
            # Check frozen band snapshot created (0600)
            self.assertTrue((rdir / "band_snapshot_frozen.json").exists())
            self.assertEqual(os.stat(rdir / "band_snapshot_frozen.json").st_mode & 0o777, 0o600)
            # Check Round 1 independent per-version counts (Inbox #53!)
            r1_sum = json.loads((rdir / "round_1/fill_r1_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(r1_sum["v1_alone_pairable"], 1)   # s1
            self.assertEqual(r1_sum["v2_alone_pairable"], 2)   # s1, s2
            self.assertEqual(r1_sum["both_pairable"], 1)       # s1
            self.assertEqual(r1_sum["v1_only_pairable"], 0)
            self.assertEqual(r1_sum["v2_only_pairable"], 1)    # s2
            self.assertEqual(r1_sum["slot2_from_v1"], 1)       # s1 locked v1 due to fixed priority
            self.assertEqual(r1_sum["slot2_from_v2"], 1)       # s2 locked v2
            r1_md = (rdir / "round_1/fill_r1_table_zh.md").read_text(encoding="utf-8")
            self.assertIn("不可把最终锁乙次数当成胜率", r1_md)
            self.assertIn("未核/淘汰原因明细", r1_md)
            # Check Round 1 outputs: s1 locked v1, s2 locked v2, s3 left single!
            r1_new = [json.loads(l) for l in (rdir / "round_1/j002_train_new_paired_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            by_sid = {r["source_id"]: r for r in r1_new}
            self.assertEqual(set(by_sid), {"s1", "s2"})
            self.assertEqual(by_sid["s1"]["slot2_version"], "math-transfer-key-step-v1")
            self.assertEqual(by_sid["s2"]["slot2_version"], "far-transfer-chain-v2")
            self.assertEqual(os.stat(rdir / "round_1/j002_train_new_paired_r1.jsonl").st_mode & 0o777, 0o600)
            # Check Round 2 ONLY ran on s3!
            r2_new = [json.loads(l) for l in (rdir / "round_2/j002_train_new_paired_r2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["source_id"] for r in r2_new], ["s3"])
            # Check merged total = 4 (orig_28 + fill_r1 + fill_r2)
            r2_merged = [json.loads(l) for l in (rdir / "round_2/j002_train_merged_paired_r2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(r2_merged), 4)
            # Check --resume reuses checkpoints without calling draft_fn again!
            calls_before = seq_idx["r1_chain"]
            res2 = run_fill_single84(
                single_hw_path=singles, existing_two_hw_path=existing_two,
                calib_lock_path=cdir / "calib_lock.json", prompt_file_path=cdir / "calib_prompt_frozen.txt",
                exclude_sids={"dev_x"}, run_dir=rdir,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should_not_redraw_on_resume")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should_not_resolve_on_resume")),
                judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should_not_rejudge_on_resume")),
                our_example_attempts_path=our16, paper_public_scores_path=paper16,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=3, expected_existing_two_count=1, target_total_paired=4,
                max_rounds=2, gen_concurrency=1, judge_concurrency=1, vote_concurrency=1, resume=True,
            )
            self.assertEqual(res2["rc"], 0)
            self.assertEqual(res2["total_paired_final"], 4)
            self.assertEqual(seq_idx["r1_chain"], calls_before)

            # Check --resume retries a transient/fatal failed judge row cleanly (Defect 2!)
            err_dir = root / "fill_retry"
            fail_once = {"hit": False}
            def _judge_fail_once(prompt: str, *, seed=None) -> str:
                if not fail_once["hit"]:
                    fail_once["hit"] = True
                    from t092_homework_screen.t092_screen_new235 import FatalEndpointError
                    raise FatalEndpointError("fatal_http_400:simulated")
                return 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'
            r_ab = run_fill_single84(
                single_hw_path=singles, existing_two_hw_path=existing_two,
                calib_lock_path=cdir / "calib_lock.json", prompt_file_path=cdir / "calib_prompt_frozen.txt",
                exclude_sids={"dev_x"}, run_dir=err_dir,
                draft_fn=_draft_seq, solve_fn=lambda p, seed=None: GOOD_HW_SOL, judge_fn=_judge_fail_once,
                our_example_attempts_path=our16, paper_public_scores_path=paper16,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=3, expected_existing_two_count=1, target_total_paired=4,
                max_rounds=1, gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(r_ab["rc"], 1)
            self.assertFalse(r_ab["formal_handoff_written"])
            r_res = run_fill_single84(
                single_hw_path=singles, existing_two_hw_path=existing_two,
                calib_lock_path=cdir / "calib_lock.json", prompt_file_path=cdir / "calib_prompt_frozen.txt",
                exclude_sids={"dev_x"}, run_dir=err_dir,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("drafts_must_be_reused")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("solves_must_be_reused")),
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}',
                our_example_attempts_path=our16, paper_public_scores_path=paper16,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=3, expected_existing_two_count=1, target_total_paired=4,
                max_rounds=1, gen_concurrency=1, judge_concurrency=1, vote_concurrency=1, resume=True,
            )
            self.assertEqual(r_res["rc"], 0)
            self.assertTrue(r_res["formal_handoff_written"])
            self.assertEqual(r_res["total_paired_final"], 4)

    def test_v1_rejected_duplicate_does_not_suppress_v2_independent_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib_dir(root)
            existing_two = _write_jl(root / "two.jsonl", [_two_row("p_orig")])
            singles = _write_jl(root / "single.jsonl", [_single_row("s1")])
            shared_prob = "Shared novel geometry problem about bisecting a trapezoidal region cleanly."
            def _draft_dup(prompt: str, *, seed=None) -> str:
                if "LENGTH for this chain:" in prompt:
                    ln = "short" if "LENGTH for this chain: short" in prompt else "long"
                    return json.dumps({
                        "status": "ok", "core_concept": "geometry", "example_key_steps": ["area"],
                        "new_task": "trapezoid", "where_copying_fails": "step 1", "length": ln,
                        "chain": [
                            {"depth": 1, "problem": shared_prob, "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 2, "problem": f"Unique chain2 {ln} {seed} step two.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 3, "problem": f"Unique chain3 {ln} {seed} step three.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                        ], "reason": "ok",
                    })
                # v1 produces the exact same text as v2 d1!
                return json.dumps({
                    "status": "ok", "core_concept": "geometry", "example_key_steps": ["area"],
                    "changed_step": "rev", "where_copying_fails": "step 1",
                    "problem": shared_prob if seed == 60000 else f"V1 unique {seed} rejected.",
                    "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                })
            # Judge rejects ALL v1 items as A, accepts v2 chain d1 as C (same problem text!)
            def _judge_split(prompt: str, *, seed=None) -> str:
                if "Unique chain2" in prompt:
                    return 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'
                if shared_prob in prompt:
                    # Only judge v2? Actually judge is blinded (identical text!), so prove v2 was NOT dropped in Stage 2!
                    return 'Ok.\n{"label":"A","failing_step":"","copy_works":true}'
                return 'Swap.\n{"label":"A","failing_step":"","copy_works":true}'
            rdir = root / "indep_run"
            res = run_fill_single84(
                single_hw_path=singles, existing_two_hw_path=existing_two,
                calib_lock_path=cdir / "calib_lock.json", prompt_file_path=cdir / "calib_prompt_frozen.txt",
                exclude_sids={"dev_x"}, run_dir=rdir,
                draft_fn=_draft_dup, solve_fn=lambda p, seed=None: GOOD_HW_SOL, judge_fn=_judge_split,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2,
                max_rounds=1, gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
            )
            # Check v2 d1 WAS verified_ready_for_judge (NOT suppressed by v1's identical text in Stage 2!)
            vrows = [json.loads(l) for l in (rdir / "round_1/verified_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            v2_d1 = [r for r in vrows if r["version"] == "far-transfer-chain-v2" and r["depth"] == 1 and r["route"] == "new_task"][0]
            self.assertEqual(v2_d1["status"], "verified_ready_for_judge")
            self.assertEqual(res["last_round_v1_alone_pairable"], 0)
            self.assertEqual(res["last_round_v2_alone_pairable"], 1)
            self.assertEqual(res["last_round_v2_only_pairable"], 1)

    def test_inbox54_tech_failures_block_formal_and_round2_and_resume_only_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib_dir(root)
            two = _write_jl(root / "two.jsonl", [_two_row("p0")])
            sng = _write_jl(root / "sng.jsonl", [_single_row("s1")])

            def _good_draft(prompt: str, *, seed=None) -> str:
                if "LENGTH for this chain:" in prompt:
                    ln = "short" if "LENGTH for this chain: short" in prompt else "long"
                    return json.dumps({
                        "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "new_task": "nt",
                        "where_copying_fails": "step 1", "length": ln,
                        "chain": [
                            {"depth": 1, "problem": f"D1_{ln}_{seed} distinct.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 2, "problem": f"D2_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 3, "problem": f"D3_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                        ], "reason": "ok",
                    })
                return json.dumps({
                    "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "changed_step": "rev",
                    "where_copying_fails": "step 2", "problem": f"V1_{seed} distinct.",
                    "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                })

            _good_judge = lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'

            # 1) Non-fatal draft failure -> rc=1, NO formal files, NO Round 2!
            hit_d = {"n": 0}
            def _bad_draft_once(prompt: str, *, seed=None) -> str:
                hit_d["n"] += 1
                if hit_d["n"] == 1:
                    raise RuntimeError("transient_draft_500")
                return _good_draft(prompt, seed=seed)
            rd1 = root / "neg_draft"
            r1 = run_fill_single84(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd1,
                draft_fn=_bad_draft_once, solve_fn=lambda p, seed=None: GOOD_HW_SOL, judge_fn=_good_judge,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=100, max_rounds=2,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(r1["rc"], 1)
            self.assertEqual(r1["rounds_executed"], 1)
            self.assertFalse(r1["formal_handoff_written"])
            self.assertTrue((rd1 / "round_1/fill_r1_diag_summary.json").exists())
            self.assertFalse((rd1 / "round_1/j002_train_new_paired_r1.jsonl").exists())
            self.assertFalse((rd1 / "round_2").exists())

            # 2) Non-fatal verifier exception -> rc=1, NO formal files, NO Round 2!
            hit_v = {"n": 0}
            def _bad_ver_once(s, a):
                hit_v["n"] += 1
                if hit_v["n"] == 1:
                    raise RuntimeError("math_verify_boom")
                return True
            rd2 = root / "neg_ver"
            r2 = run_fill_single84(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd2,
                draft_fn=_good_draft, solve_fn=lambda p, seed=None: GOOD_HW_SOL, judge_fn=_good_judge,
                verify_fn=_bad_ver_once, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=100, max_rounds=2,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(r2["rc"], 1)
            self.assertEqual(r2["rounds_executed"], 1)
            self.assertFalse(r2["formal_handoff_written"])
            self.assertFalse((rd2 / "round_1/j002_train_new_paired_r1.jsonl").exists())
            self.assertFalse((rd2 / "round_2").exists())

            # 3) Non-fatal solver failure -> rc=1, NO formal files; then --resume retries ONLY that 1 failed solve!
            hit_s = {"n": 0}
            def _bad_solve_once(p, seed=None) -> str:
                hit_s["n"] += 1
                if hit_s["n"] == 1:
                    raise RuntimeError("transient_solver_503")
                return GOOD_HW_SOL
            rd3 = root / "neg_solve_resume"
            r3a = run_fill_single84(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd3,
                draft_fn=_good_draft, solve_fn=_bad_solve_once, judge_fn=_good_judge,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(r3a["rc"], 1)
            self.assertFalse(r3a["formal_handoff_written"])
            self.assertFalse((rd3 / "round_1/j002_train_new_paired_r1.jsonl").exists())
            resumed_solves = {"n": 0}
            def _count_resume_solve(p, seed=None) -> str:
                resumed_solves["n"] += 1
                return GOOD_HW_SOL
            r3b = run_fill_single84(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd3,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_redraw_on_resume")),
                solve_fn=_count_resume_solve,
                judge_fn=_good_judge,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1, resume=True,
            )
            self.assertEqual(resumed_solves["n"], 1)  # retried ONLY the 1 failed solve!
            self.assertEqual(r3b["rc"], 0)
            self.assertTrue(r3b["formal_handoff_written"])
            self.assertEqual(r3b["total_paired_final"], 2)

    def test_inbox55_single_vote_tech_fail_resume_order_wall_clock_and_handoff_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib_dir(root)
            two = _write_jl(root / "two.jsonl", [_two_row("p0")])
            sng = _write_jl(root / "sng.jsonl", [_single_row("s1"), _single_row("s2")])

            def _good_draft_for(sid_tag: str = ""):
                def _fn(prompt: str, *, seed=None) -> str:
                    if "LENGTH for this chain:" in prompt:
                        ln = "short" if "LENGTH for this chain: short" in prompt else "long"
                        return json.dumps({
                            "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "new_task": "nt",
                            "where_copying_fails": "step 1", "length": ln,
                            "chain": [
                                {"depth": 1, "problem": f"CH1_{sid_tag}_{ln}_{seed} distinct.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                                {"depth": 2, "problem": f"CH2_{sid_tag}_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                                {"depth": 3, "problem": f"CH3_{sid_tag}_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                            ], "reason": "ok",
                        })
                    return json.dumps({
                        "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "changed_step": "rev",
                        "where_copying_fails": "step 2", "problem": f"V1_{sid_tag}_{seed} distinct.",
                        "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                    })
                return _fn

            # 1) Single-vote judge transient failure WITH 2/3 majority -> rc=1, NO formal files, NO Round 2;
            #    then --resume retries ONLY that 1 failed judge item without redrawing/resolving!
            sng1 = _write_jl(root / "sng1.jsonl", [_single_row("s1")])
            vote_hits = {"n": 0}
            def _judge_one_vote_boom(prompt: str, *, seed=None) -> str:
                vote_hits["n"] += 1
                if vote_hits["n"] == 1:
                    raise RuntimeError("transient_single_vote_timeout")
                return 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'

            rd_v = root / "neg_single_vote"
            rv1 = run_fill_single84(
                single_hw_path=sng1, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd_v,
                draft_fn=_good_draft_for("sv"), solve_fn=lambda p, seed=None: GOOD_HW_SOL, judge_fn=_judge_one_vote_boom,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=100, max_rounds=2,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(rv1["rc"], 1)
            self.assertEqual(rv1["rounds_executed"], 1)
            self.assertFalse(rv1["formal_handoff_written"])
            self.assertEqual(rv1["status"], "T092_FILL_R1_DONE_WITH_TECH_FAILURES")
            self.assertFalse((rd_v / "round_1/j002_train_new_paired_r1.jsonl").exists())
            self.assertFalse((rd_v / "round_2").exists())
            j_diag = json.loads((rd_v / "round_1/fill_r1_diag_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(j_diag["unresolved_judge_tech"], 1)
            j_rows = [json.loads(l) for l in (rd_v / "round_1/judged_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(j_rows[0]["outcome"], "C")  # had 2/3 majority yet STILL blocked!
            self.assertEqual(j_rows[0]["tech_failures"], 1)

            rejudged = {"n": 0}
            def _judge_clean(prompt: str, *, seed=None) -> str:
                rejudged["n"] += 1
                return 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'
            rv2 = run_fill_single84(
                single_hw_path=sng1, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd_v,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_redraw_on_single_vote_resume")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_resolve_on_single_vote_resume")),
                judge_fn=_judge_clean,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1, resume=True,
            )
            self.assertEqual(rejudged["n"], 3)  # exactly 1 candidate x 3 votes retried!
            self.assertEqual(rv2["rc"], 0)
            self.assertTrue(rv2["formal_handoff_written"])

            # 2) --resume replays pos_idx order: earlier retried item (seed 60000) is NOT suppressed by
            #    later resumed identical-text item (seed 60031), AND handoff contains zero duplicate texts!
            dup_txt = "Identical novel parabola intersection problem for replay order test."
            def _draft_replay(prompt: str, *, seed=None) -> str:
                if "LENGTH for this chain:" in prompt:
                    ln = "short" if "LENGTH for this chain: short" in prompt else "long"
                    return json.dumps({
                        "status": "ok", "core_concept": "quad", "example_key_steps": ["eq"], "new_task": "nt",
                        "where_copying_fails": "step 1", "length": ln,
                        "chain": [
                            {"depth": 1, "problem": f"RPL_CH1_{ln}_{seed} distinct.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 2, "problem": f"RPL_CH2_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 3, "problem": f"RPL_CH3_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                        ], "reason": "ok",
                    })
                ptxt = dup_txt if seed in (60000, 60031) else f"RPL_V1_{seed} distinct."
                return json.dumps({
                    "status": "ok", "core_concept": "quad", "example_key_steps": ["eq"], "changed_step": "rev",
                    "where_copying_fails": "step 2", "problem": ptxt,
                    "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                })
            solve_hit = {"n": 0}
            def _solve_fail_first(prompt: str, *, seed=None) -> str:
                solve_hit["n"] += 1
                if solve_hit["n"] == 1:
                    raise RuntimeError("transient_first_pos_solve_err")
                return GOOD_HW_SOL
            rd_o = root / "resume_pos_order"
            ro1 = run_fill_single84(
                single_hw_path=sng1, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd_o,
                draft_fn=_draft_replay, solve_fn=_solve_fail_first,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(ro1["rc"], 1)
            ro2 = run_fill_single84(
                single_hw_path=sng1, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd_o,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_redraw_replay")),
                solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1, resume=True,
            )
            self.assertEqual(ro2["rc"], 0)
            vrows = [json.loads(l) for l in (rd_o / "round_1/verified_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            latest_v = {r["cand_key"]: r for r in vrows}
            # Earlier pos r1|v1|s1|easy|0 MUST be verified_ready_for_judge (NOT rejected_duplicate by easy|1)!
            self.assertEqual(latest_v["r1|v1|s1|easy|0"]["status"], "verified_ready_for_judge")
            r1_new = [json.loads(l) for l in (rd_o / "round_1/j002_train_new_paired_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            from t092_homework_screen.t092_core import normalize_t023_text
            norms = [normalize_t023_text(h["problem"]) for h in r1_new[0]["homeworks"]]
            self.assertEqual(len(norms), len(set(norms)))

            # 3) Cumulative batch_started_epoch persisted in band_snapshot_frozen.json (NOT reset on --resume!)
            old_epoch = 1000.0
            rd_to = root / "cum_wall_timeout"
            rd_to.mkdir(parents=True, exist_ok=True)
            (rd_to / "band_snapshot_frozen.json").write_text(json.dumps({
                "source_batch_id": "2c8d82b4ae574b24",
                "batch_started_epoch": old_epoch,
                "our_16_stats": {},
                "band_by_sid": {"s1": {"band": "5-11", "source": "missing_default_medium", "lengths": ["short", "long"], "conflict": False}},
            }), encoding="utf-8")
            r_to = run_fill_single84(
                single_hw_path=sng1, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd_to,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must_stop_on_cumulative_wall_timeout")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must_stop_on_cumulative_wall_timeout")),
                judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must_stop_on_cumulative_wall_timeout")),
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1, max_wall_seconds=60, resume=True,
            )
            self.assertEqual(r_to["rc"], 2)
            self.assertEqual(r_to["status"], "T092_FILL_R1_PARTIAL_BUDGET")
            self.assertFalse(r_to["formal_handoff_written"])
            self.assertEqual(json.loads((rd_to / "band_snapshot_frozen.json").read_text(encoding="utf-8"))["batch_started_epoch"], old_epoch)

            # 4) Cross-problem & same-chain exact-text duplicate protection in merged handoff homeworks[]!
            cross_dup = "Exact same text shared across s1 and s2 and inside same chain."
            def _draft_cross(prompt: str, *, seed=None) -> str:
                if "LENGTH for this chain:" in prompt:
                    ln = "short" if "LENGTH for this chain: short" in prompt else "long"
                    return json.dumps({
                        "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "new_task": "nt",
                        "where_copying_fails": "step 1", "length": ln,
                        "chain": [
                            {"depth": 1, "problem": cross_dup, "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 2, "problem": cross_dup, "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 3, "problem": f"XCH3_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                        ], "reason": "ok",
                    })
                return json.dumps({
                    "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "changed_step": "rev",
                    "where_copying_fails": "step 2", "problem": cross_dup if seed in (60000, 60248) else f"XV1_{seed} distinct.",
                    "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                })
            rd_x = root / "cross_dedup"
            rx = run_fill_single84(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"}, run_dir=rd_x,
                draft_fn=_draft_cross, solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=2, expected_existing_two_count=1, target_total_paired=3, max_rounds=1,
                gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(rx["rc"], 0)
            merged_x = [json.loads(l) for l in (rd_x / "round_1/j002_train_merged_paired_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            all_norms = [normalize_t023_text(h["problem"]) for r in merged_x for h in r["homeworks"]]
            self.assertEqual(len(all_norms), len(set(all_norms)))  # ZERO exact duplicates across entire handoff!
            self.assertEqual(sum(1 for n in all_norms if n == normalize_t023_text(cross_dup)), 1)

    def test_dual_mock_http_cli_fatal_400_and_overlap_guard(self) -> None:
        state = {"chat_hits_19110": 0, "comp_hits_19110": 0, "force_400": False}

        class _H27B(BaseHTTPRequestHandler):
            def log_message(self, *a): return
            def do_GET(self):
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": "Qwen3.6-27B"}]}).encode())
            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                pl = json.loads(self.rfile.read(ln).decode())
                prompt = pl["messages"][0]["content"]
                if "[PROBLEM]" in prompt:
                    content = GOOD_HW_SOL
                elif "LENGTH for this chain:" in prompt:
                    ln_s = "short" if "LENGTH for this chain: short" in prompt else "long"
                    content = json.dumps({
                        "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "new_task": "nt",
                        "where_copying_fails": "step 1", "length": ln_s,
                        "chain": [
                            {"depth": 1, "problem": f"HTTP_C1_{pl.get('seed')} distinct.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 2, "problem": f"HTTP_C2_{pl.get('seed')} distinct.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                            {"depth": 3, "problem": f"HTTP_C3_{pl.get('seed')} distinct.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                        ], "reason": "ok",
                    })
                else:
                    content = json.dumps({
                        "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "changed_step": "rev",
                        "where_copying_fails": "step 2", "problem": f"HTTP_V1_{pl.get('seed')} distinct.",
                        "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
                    })
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

        class _HQ4(BaseHTTPRequestHandler):
            def log_message(self, *a): return
            def do_GET(self):
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": "Qwen4-35B-A3B"}]}).encode())
            def do_POST(self):
                if self.path == "/v1/chat/completions":
                    state["chat_hits_19110"] += 1
                    self.send_response(400); self.end_headers(); return
                state["comp_hits_19110"] += 1
                if state["force_400"]:
                    self.send_response(400); self.send_header("Content-Type", "application/json"); self.end_headers()
                    self.wfile.write(json.dumps({"error": "forced_400"}).encode()); return
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"text": 'Ok.\n{"label":"C","failing_step":"changed setup","copy_works":false}'}]}).encode())

        s27 = ThreadingHTTPServer(("127.0.0.1", 0), _H27B)
        sq4 = ThreadingHTTPServer(("127.0.0.1", 0), _HQ4)
        p27, pq4 = s27.server_address[1], sq4.server_address[1]
        threading.Thread(target=s27.serve_forever, daemon=True).start()
        threading.Thread(target=sq4.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cdir = _make_calib_dir(root)
                two = _write_jl(root / "two.jsonl", [_two_row("p0")])
                sng = _write_jl(root / "sng.jsonl", [_single_row("s1")])
                excl = _write_jl(root / "excl.jsonl", [{"source_id": "dev_z"}])
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["PYTHONPATH"] = str(Path(__file__).resolve().parent)

                # 1) Normal HTTP run (only /v1/completions hit on Qwen4!)
                r_ok = root / "r_ok"
                p_ok = subprocess.run([
                    sys.executable, "-B", "-m", "t092_homework_screen.t092_fill_single84",
                    "--single-hw-jsonl", str(sng), "--existing-two-hw-jsonl", str(two),
                    "--calib-lock", str(cdir / "calib_lock.json"), "--prompt-file", str(cdir / "calib_prompt_frozen.txt"),
                    "--exclude-sids", str(excl), "--run-dir", str(r_ok),
                    "--drafter-url", f"http://127.0.0.1:{p27}", "--drafter-model", "Qwen3.6-27B",
                    "--judge-url", f"http://127.0.0.1:{pq4}", "--judge-model", "Qwen4-35B-A3B",
                    "--expected-single-count", "1", "--expected-existing-two-count", "1",
                    "--target-total-paired", "2", "--max-rounds", "1",
                    "--gen-concurrency", "1", "--judge-concurrency", "1", "--vote-concurrency", "1",
                    "--skip-require-math-verify",
                ], env=env, capture_output=True, text=True, check=False)
                self.assertEqual(p_ok.returncode, 0, msg=p_ok.stdout + p_ok.stderr)
                self.assertIn("total_paired_final: 2", p_ok.stdout)
                self.assertIn("PROGRESS_STAGE round=1 stage=draft", p_ok.stdout)
                self.assertIn("PROGRESS_STAGE round=1 stage=verify", p_ok.stdout)
                self.assertIn("PROGRESS_STAGE round=1 stage=judge", p_ok.stdout)
                self.assertEqual(state["chat_hits_19110"], 0)
                self.assertGreater(state["comp_hits_19110"], 0)

                # 2) Fatal HTTP 400 on Qwen4 aborts cleanly and writes NO formal files!
                state["force_400"] = True
                r_err = root / "r_err"
                p_err = subprocess.run([
                    sys.executable, "-B", "-m", "t092_homework_screen.t092_fill_single84",
                    "--single-hw-jsonl", str(sng), "--existing-two-hw-jsonl", str(two),
                    "--calib-lock", str(cdir / "calib_lock.json"), "--prompt-file", str(cdir / "calib_prompt_frozen.txt"),
                    "--exclude-sids", str(excl), "--run-dir", str(r_err),
                    "--drafter-url", f"http://127.0.0.1:{p27}", "--drafter-model", "Qwen3.6-27B",
                    "--judge-url", f"http://127.0.0.1:{pq4}", "--judge-model", "Qwen4-35B-A3B",
                    "--expected-single-count", "1", "--expected-existing-two-count", "1",
                    "--target-total-paired", "2", "--max-rounds", "1",
                    "--gen-concurrency", "1", "--judge-concurrency", "1", "--vote-concurrency", "1",
                    "--skip-require-math-verify",
                ], env=env, capture_output=True, text=True, check=False)
                self.assertEqual(p_err.returncode, 1, msg=p_err.stdout + p_err.stderr)
                self.assertIn("formal_handoff_written: False", p_err.stdout)
                self.assertTrue((r_err / "round_1/fill_r1_diag_summary.json").exists())
                self.assertFalse((r_err / "round_1/j002_train_new_paired_r1.jsonl").exists())

                # 3) Dev overlap rejected before any call (rc=4)
                excl_bad = _write_jl(root / "excl_bad.jsonl", [{"source_id": "s1"}])
                p_ov = subprocess.run([
                    sys.executable, "-B", "-m", "t092_homework_screen.t092_fill_single84",
                    "--single-hw-jsonl", str(sng), "--existing-two-hw-jsonl", str(two),
                    "--calib-lock", str(cdir / "calib_lock.json"), "--prompt-file", str(cdir / "calib_prompt_frozen.txt"),
                    "--exclude-sids", str(excl_bad), "--run-dir", str(root / "r_ov"),
                    "--drafter-url", f"http://127.0.0.1:{p27}", "--drafter-model", "Qwen3.6-27B",
                    "--judge-url", f"http://127.0.0.1:{pq4}", "--judge-model", "Qwen4-35B-A3B",
                    "--expected-single-count", "1", "--expected-existing-two-count", "1",
                ], env=env, capture_output=True, text=True, check=False)
                self.assertEqual(p_ov.returncode, 4, msg=p_ov.stdout + p_ov.stderr)
                self.assertIn("single_dev_overlap", p_ov.stdout)
        finally:
            s27.shutdown(); s27.server_close()
            sq4.shutdown(); sq4.server_close()


if __name__ == "__main__":
    unittest.main()
