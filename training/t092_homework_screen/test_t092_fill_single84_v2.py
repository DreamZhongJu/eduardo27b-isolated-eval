"""Synthetic regression tests for `t092_fill_single84_v2.py` (Inbox #61-#66)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from t092_homework_screen.t092_core import SecurityBoundaryError, normalize_t023_text
from t092_homework_screen.t092_fill_single84 import _plan_round_drafts
from t092_homework_screen.t092_fill_single84_v2 import audit_prior_run, run_fill_single84_v2

GOOD_EX = "A store sells pens for 3 dollars each and notebooks for 5 dollars each. Total 12 items cost 46 dollars. How many notebooks?"
GOOD_EX_SOL = "Step 1: x + y = 12 and 3x + 5y = 46. Step 2: 2y = 10 so y = 5. Answer: \\boxed{5}."
GOOD_HW_SOL = "Step 1: Set up the reversed equation cleanly. Step 2: Solve carefully. Answer: \\boxed{7}."

LOCKED_V1_TPL = (
    "Compare example and homework.\n"
    "[EXAMPLE] {example}\n"
    "[EXAMPLE SOLUTION] {example_solution}\n"
    "[HOMEWORK] {homework}\n"
    "[HOMEWORK SOLUTION] {homework_solution}\n"
)


def _wjl(path: Path, rows: list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def _make_calib(root: Path) -> Path:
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
        "run_batch_id": bid, "source_id": sid, "split": "train",
        "source_problem": GOOD_EX, "source_answer": "5", "source_solution": GOOD_EX_SOL,
        "homeworks": [{
            "homework_id": f"slot1_{sid}",
            "problem": f"Existing qualified far homework for {sid} about crates and weights.",
            "solution": GOOD_HW_SOL, "answer": "7", "grade_label": "C",
            "source_type": "self_built", "origin": "self_generated", "is_old_reused": True,
        }],
    }


def _two_row(sid: str, bid: str = "2c8d82b4ae574b24") -> dict:
    return {
        "run_batch_id": bid, "source_id": sid, "split": "train",
        "source_problem": GOOD_EX, "source_answer": "5", "source_solution": GOOD_EX_SOL,
        "homeworks": [
            {"homework_id": f"orig1_{sid}", "problem": f"Orig 1 for {sid}", "solution": GOOD_HW_SOL, "answer": "7", "grade_label": "C", "source_type": "self_built", "origin": "self_generated"},
            {"homework_id": f"orig2_{sid}", "problem": f"Orig 2 for {sid}", "solution": GOOD_HW_SOL, "answer": "7", "grade_label": "D", "source_type": "self_built", "origin": "supplement_self_generated"},
        ],
    }


def _write_prior_snap_and_proof(pdir: Path, sid: str = "s1", *, round_idx: int = 1, last_line: str = "PROGRESS_STAGE round=1 stage=draft done=0/8 elapsed_s=0", legacy: bool = True) -> Path:
    pdir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    (pdir / "band_snapshot_frozen.json").write_text(json.dumps({
        "source_batch_id": "2c8d82b4ae574b24",
        "batch_started_epoch": now - 120.0,
        "batch_finished_epoch": now - 20.0,
        "our_16_stats": {"accepted_complete_16": 0, "skipped_incomplete": 0},
        "band_by_sid": {sid: {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
    }), encoding="utf-8")
    rdir = pdir / f"round_{round_idx}"
    rdir.mkdir(parents=True, exist_ok=True)
    st = f"T092_FILL_R{round_idx}_PARTIAL_BUDGET" if legacy else f"T092_FILL_V2_R{round_idx}_PARTIAL_BUDGET"
    (rdir / f"fill_r{round_idx}_diag_summary.json").write_text(json.dumps({
        "round_idx": round_idx, "source_batch_id": "2c8d82b4ae574b24",
        "status": st, "rc": 2, "draft_calls": 0, "calls": 0, "failures": 0,
    }), encoding="utf-8")
    log_p = pdir / "prior.log"
    log_p.write_text(f"{last_line}\nstatus: {st}\nrc_shell: 2\n", encoding="utf-8")
    return log_p


def _draft_payloads(dup_prob: str | None = None):
    def _fn(prompt: str, *, seed=None) -> str:
        if "LENGTH for this chain:" in prompt:
            ln = "short" if "LENGTH for this chain: short" in prompt else "long"
            return json.dumps({
                "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "new_task": "nt",
                "where_copying_fails": "step 1", "length": ln,
                "chain": [
                    {"depth": 1, "problem": f"V2_CH1_{ln}_{seed} distinct.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                    {"depth": 2, "problem": f"V2_CH2_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                    {"depth": 3, "problem": f"V2_CH3_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
                ], "reason": "ok",
            })
        ptxt = dup_prob if (dup_prob and seed in (60000, 60031)) else f"V2_S1_{seed} distinct."
        return json.dumps({
            "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "changed_step": "rev",
            "where_copying_fails": "step 2", "problem": ptxt, "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
        })
    return _fn


class TestT092FillSingle84V2(unittest.TestCase):
    def test_4way_proof_and_empty_draft_and_legit_nobody_terminals_zero_redraw(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])

            # 1) Empty verified_r1.jsonl WITHOUT log/diag proof -> FAIL CLOSED (indeterminate_prior_round)!
            bad_p = root / "no_proof"
            (bad_p / "round_1").mkdir(parents=True, exist_ok=True)
            (bad_p / "band_snapshot_frozen.json").write_text(json.dumps({
                "source_batch_id": "2c8d82b4ae574b24", "batch_started_epoch": time.time() - 60,
                "band_by_sid": {"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
            }), encoding="utf-8")
            with self.assertRaises(SecurityBoundaryError):
                run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "r_fail_noproof", prior_run_dir=bad_p, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: "", judge_fn=lambda *a, **k: "",
                )

            # 2) Legacy run with HTTP 200 EMPTY raw_draft="" AND legitimate no-body solver terminals
            #    (verify_unverified, verify_parse_empty, verify_answer_only) -> ZERO re-draw, ZERO re-solve!
            leg = root / "leg_terminals"
            log_p = _write_prior_snap_and_proof(leg, "s1", last_line="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=50")
            jobs = _plan_round_drafts(
                [_single_row("s1")], round_idx=1,
                band_by_sid={"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
                previous_by_sid={"s1": []},
            )
            dfn = _draft_payloads()
            draft_rows = []
            for i, jb in enumerate(jobs):
                seed = 50000 + 10000 + jb["global_draft_idx"] * 31
                # Make draft index 5 (hard|1) a successful HTTP 200 EMPTY output!
                raw_d = "" if i == 5 else dfn(jb["prompt"], seed=seed)
                draft_rows.append({
                    "draft_key": jb["draft_key"], "round_idx": 1, "version": jb["version"],
                    "version_order": jb["version_order"], "order_idx": jb["order_idx"], "source_id": "s1",
                    "example_band": "5-11", "example_band_source": "paper_public_16",
                    "target_difficulty": jb["target_difficulty"], "route": jb["route"], "length": jb["length"],
                    "chain_id": jb["chain_id"], "slot_idx": jb["slot_idx"],
                    "raw_draft": raw_d, "calls": 1, "tech_failures": 0, "fatal_error": "",
                })
            _wjl(leg / "round_1/drafts_r1.jsonl", draft_rows)
            # Mark easy|0 verify_unverified, easy|1 verify_parse_empty, medium|0 verify_answer_only (all no-body!)
            # Mark medium|1 verified_ready_for_judge WITH body!
            _wjl(leg / "round_1/verified_r1.jsonl", [
                {"cand_key": "r1|v1|s1|easy|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_0", "pos_idx": 0, "status": "verify_unverified", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|easy|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_1", "pos_idx": 1, "status": "verify_parse_empty", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|medium|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_medium_0", "pos_idx": 2, "status": "verify_answer_only", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|medium|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_medium_1", "pos_idx": 3, "status": "verified_ready_for_judge", "homework_solution": GOOD_HW_SOL, "solve_calls": 1, "tech_failures": 0},
            ])
            # Attach 2 valid clean tickets ONLY to verified medium|1 (pos_idx=3, base_seed=100+3*17=151), leaving v2 missing!
            _wjl(leg / "round_1/judged_r1.jsonl", [{
                "cand_key": "r1|v1|s1|medium|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_medium_1", "pos_idx": 3, "prefilter_hit": False,
                "vote_tickets": [
                    {"ticket_id": "t0", "v_idx": 0, "attempt": 0, "seed": 151 + 0 * 1009, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
                    {"ticket_id": "t1", "v_idx": 1, "attempt": 0, "seed": 151 + 1 * 1009, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
                ],
            }])

            solve_cnt = {"n": 0}
            judge_seeds = []
            r_out = root / "r_leg_clean"
            res = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=r_out, prior_run_dir=leg, prior_log_path=log_p, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must_not_redraw_empty_ok_draft")),
                solve_fn=lambda p, seed=None: (solve_cnt.__setitem__("n", solve_cnt["n"] + 1) or GOOD_HW_SOL),
                judge_fn=lambda p, seed=None: (judge_seeds.append(seed) or 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'),
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res["rc"], 0)
            # 12 pos - 1 empty draft (hard|1) - 3 locked legit terminals - 1 recovered verified = 7 genuinely new solves!
            self.assertEqual(solve_cnt["n"], 7)
            # medium|1 ONLY called missing v2 (seed = 151 + 2*1009 = 2169), NEVER v0 (151) or v1 (1160)!
            self.assertIn(2169, judge_seeds)
            self.assertNotIn(151, judge_seeds)
            self.assertNotIn(1160, judge_seeds)
            vmap = {r["cand_key"]: r["status"] for r in [json.loads(l) for l in (r_out / "round_1/verified_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
            self.assertEqual(vmap["r1|v1|s1|easy|0"], "verify_unverified")
            self.assertEqual(vmap["r1|v1|s1|easy|1"], "verify_parse_empty")
            self.assertEqual(vmap["r1|v1|s1|medium|0"], "verify_answer_only")
            self.assertEqual(vmap["r1|v1|s1|hard|1"], "not_generated")

    def test_unbound_ticket_on_solver_failed_and_tech_failure_and_solution_change_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])

            # Exact Inbox #65 counterexample (old 4944af6 test lines 206-218):
            # easy|0 is `solver_failed` yet carries old clean v0/v1 tickets -> MUST raise SecurityBoundaryError!
            leg = root / "leg_bad_ticket"
            log_p = _write_prior_snap_and_proof(leg, "s1", last_line="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=50")
            jobs = _plan_round_drafts(
                [_single_row("s1")], round_idx=1,
                band_by_sid={"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
                previous_by_sid={"s1": []},
            )
            dfn = _draft_payloads()
            _wjl(leg / "round_1/drafts_r1.jsonl", [{
                "draft_key": jb["draft_key"], "round_idx": 1, "version": jb["version"],
                "version_order": jb["version_order"], "order_idx": jb["order_idx"], "source_id": "s1",
                "example_band": "5-11", "example_band_source": "paper_public_16",
                "target_difficulty": jb["target_difficulty"], "route": jb["route"], "length": jb["length"],
                "chain_id": jb["chain_id"], "slot_idx": jb["slot_idx"],
                "raw_draft": dfn(jb["prompt"], seed=50000 + 10000 + jb["global_draft_idx"] * 31),
                "calls": 1, "tech_failures": 0, "fatal_error": "",
            } for jb in jobs])
            _wjl(leg / "round_1/verified_r1.jsonl", [
                {"cand_key": "r1|v1|s1|easy|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_0", "pos_idx": 0, "status": "solver_failed", "homework_solution": "", "solve_calls": 1, "tech_failures": 1},
            ])
            _wjl(leg / "round_1/judged_r1.jsonl", [{
                "cand_key": "r1|v1|s1|easy|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_0", "pos_idx": 0, "prefilter_hit": False,
                "vote_tickets": [
                    {"ticket_id": "t0", "v_idx": 0, "attempt": 0, "seed": 100, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
                ],
            }])
            with self.assertRaises(SecurityBoundaryError):
                run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "r_block_bad_tk", prior_run_dir=leg, prior_log_path=log_p, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: "", judge_fn=lambda *a, **k: "",
                )

    def test_write_ahead_raw_solves_and_two_round_budget_handoff_and_deadline_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])
            p0 = root / "p0"
            log0 = _write_prior_snap_and_proof(p0, "s1", last_line="PROGRESS_STAGE round=1 stage=draft done=0/8 elapsed_s=0", legacy=False)

            # Batch 1: all 12 raw solves persisted, then judge rejects all R1 as A -> moves to R2 -> hits deadline!
            b1 = root / "b1"
            res1 = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b1, prior_run_dir=p0, prior_log_path=log0, confirm_prior_stopped=True,
                draft_fn=_draft_payloads(), solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res1["rc"], 0)
            self.assertTrue((b1 / "round_1/raw_solves_r1.jsonl").exists())
            log1 = b1 / "b1.log"
            log1.write_text("PROGRESS_V2 round=1 stage=draft done=8/8 new_elapsed_s=1\nstatus: T092_FILL_V2_R1_DONE\nrc_shell: 0\n", encoding="utf-8")

            # Batch 2: 100% cache hit, yet hard_deadline_epoch reserve already hit -> rc=2, NO formal files!
            b2 = root / "b2_dl"
            res2 = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b2, prior_run_dir=b1, prior_log_path=log1, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_redraw")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_resolve")),
                judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_rejudge")),
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
                hard_deadline_epoch=time.time() + 100.0, safety_reserve_seconds=900,
            )
            self.assertEqual(res2["rc"], 2)
            self.assertEqual(res2["budget_stop_reason"], "hard_deadline_reserve_reached")
            self.assertFalse(res2["formal_handoff_written"])

            # Batch 3: CLI --audit-prior-only needs NO dummy --calib-lock / --exclude-sids / --existing-two!
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
            p_aud = subprocess.run([
                sys.executable, "-B", "-m", "t092_homework_screen.t092_fill_single84_v2",
                "--single-hw-jsonl", str(sng), "--prior-run-dir", str(b1),
                "--prior-log-path", str(log1), "--audit-prior-only",
            ], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p_aud.returncode, 0, msg=p_aud.stdout + p_aud.stderr)
            self.assertIn("PRIOR_AUDIT_OK", p_aud.stdout)
            self.assertIn("proof_kind: clean_done", p_aud.stdout)

    def test_inbox67_empty_raw_solve_ticket_gap_parse_mismatch_and_r1_frozen_to_r2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])

            # 1) Empty raw_solution="" (status=ok, tech_failures=0) -> verify_answer_only, ZERO re-solve!
            p_empty = root / "p_empty_sol"
            log_e = _write_prior_snap_and_proof(p_empty, "s1", last_line="PROGRESS_V2 round=1 stage=draft done=8/8 new_elapsed_s=1", legacy=False)
            jobs = _plan_round_drafts(
                [_single_row("s1")], round_idx=1,
                band_by_sid={"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
                previous_by_sid={"s1": []},
            )
            dfn = _draft_payloads()
            _wjl(p_empty / "round_1/drafts_r1.jsonl", [{
                "draft_key": jb["draft_key"], "round_idx": 1, "version": jb["version"],
                "version_order": jb["version_order"], "order_idx": jb["order_idx"], "source_id": "s1",
                "example_band": "5-11", "example_band_source": "paper_public_16",
                "target_difficulty": jb["target_difficulty"], "route": jb["route"], "length": jb["length"],
                "chain_id": jb["chain_id"], "slot_idx": jb["slot_idx"],
                "raw_draft": dfn(jb["prompt"], seed=50000 + 10000 + jb["global_draft_idx"] * 31),
                "calls": 1, "tech_failures": 0, "fatal_error": "",
            } for jb in jobs])
            _wjl(p_empty / "round_1/raw_solves_r1.jsonl", [
                {"cand_key": "r1|v1|s1|easy|0", "pos_idx": 0, "raw_solution": "", "status": "ok", "calls": 1, "tech_failures": 0, "fatal_error": ""},
            ])
            solved_keys = {"n": 0}
            r_emp = root / "r_emp_out"
            res_e = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=r_emp, prior_run_dir=p_empty, prior_log_path=log_e, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_redraw")),
                solve_fn=lambda p, seed=None: (solved_keys.__setitem__("n", solved_keys["n"] + 1) or GOOD_HW_SOL),
                judge_fn=lambda p, seed=None: 'Swap.\n{"label":"A","failing_step":"","copy_works":true}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res_e["rc"], 0)
            self.assertEqual(solved_keys["n"], 11)  # easy|0 was NOT re-solved!
            vmap = {r["cand_key"]: r["status"] for r in [json.loads(l) for l in (r_emp / "round_1/verified_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
            self.assertEqual(vmap["r1|v1|s1|easy|0"], "verify_answer_only")
            self.assertEqual(res_e["prior_timing_meta"]["prior_elapsed_basis"], "actual_start_finish")

            # 2) Missing batch_finished_epoch reports prior_elapsed_basis == "mtime_estimate"
            p_mt = root / "p_mtime"
            log_m = _write_prior_snap_and_proof(p_mt, "s1", last_line="PROGRESS_V2 round=1 stage=draft done=0/8 new_elapsed_s=0", legacy=False)
            snap_m = json.loads((p_mt / "band_snapshot_frozen.json").read_text(encoding="utf-8"))
            snap_m.pop("batch_finished_epoch", None)
            (p_mt / "band_snapshot_frozen.json").write_text(json.dumps(snap_m), encoding="utf-8")
            aud_m = audit_prior_run(prior_run_dir=p_mt, prior_log_path=log_m, single_hw_path=sng)
            self.assertEqual(aud_m["prior_timing_meta"]["prior_elapsed_basis"], "mtime_estimate")

            # 3) Ticket attempt gap (a1 present without a0) -> SecurityBoundaryError!
            p_gap = root / "p_gap"
            (p_gap / "round_1").mkdir(parents=True, exist_ok=True)
            for fn in ("drafts_r1.jsonl", "raw_solves_r1.jsonl", "verified_r1.jsonl", "fill_r1_summary.json"):
                (p_gap / "round_1" / fn).write_text((r_emp / "round_1" / fn).read_text(encoding="utf-8"), encoding="utf-8")
            (p_gap / "band_snapshot_frozen.json").write_text((r_emp / "band_snapshot_frozen.json").read_text(encoding="utf-8"), encoding="utf-8")
            _wjl(p_gap / "round_1/vote_tickets_r1.jsonl", [
                {"cand_key": "r1|v1|s1|easy|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_1", "pos_idx": 1, "bound_solution": GOOD_HW_SOL, "ticket_id": "t1", "v_idx": 0, "attempt": 1, "seed": 117 + 9176, "parse_ok": True, "valid": True, "label": "A", "copy_works": True, "failing_step": "", "reason": "ok", "response_text": 'Swap.\n{"label":"A","failing_step":"","copy_works":true}'},
            ])
            with self.assertRaises(SecurityBoundaryError):
                run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "r_gap_fail", prior_run_dir=p_gap, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: "", judge_fn=lambda *a, **k: "",
                )

            # 4) Ticket echo-vs-parse mismatch (response says A, stored label says C) -> SecurityBoundaryError!
            p_mis = root / "p_mis"
            (p_mis / "round_1").mkdir(parents=True, exist_ok=True)
            for fn in ("drafts_r1.jsonl", "raw_solves_r1.jsonl", "verified_r1.jsonl", "fill_r1_summary.json"):
                (p_mis / "round_1" / fn).write_text((r_emp / "round_1" / fn).read_text(encoding="utf-8"), encoding="utf-8")
            (p_mis / "band_snapshot_frozen.json").write_text((r_emp / "band_snapshot_frozen.json").read_text(encoding="utf-8"), encoding="utf-8")
            _wjl(p_mis / "round_1/vote_tickets_r1.jsonl", [
                {"cand_key": "r1|v1|s1|easy|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_1", "pos_idx": 1, "bound_solution": GOOD_HW_SOL, "ticket_id": "t0", "v_idx": 0, "attempt": 0, "seed": 117, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Swap.\n{"label":"A","failing_step":"","copy_works":true}'},
            ])
            with self.assertRaises(SecurityBoundaryError):
                run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "r_mis_fail", prior_run_dir=p_mis, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: "", judge_fn=lambda *a, **k: "",
                )

            # 5) Frozen Round 1 (all A -> 0 newly paired) imports cleanly into Round 2 where s1 passes C!
            r_r2 = root / "r_r1_to_r2"
            res_r2 = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=r_r2, prior_run_dir=r_emp, confirm_prior_stopped=True,
                draft_fn=lambda prompt, seed=None: _draft_payloads()(prompt, seed=seed),
                solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"r2","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res_r2["rc"], 0)
            self.assertEqual(res_r2["rounds_executed"], 2)
            self.assertEqual(res_r2["total_paired_final"], 2)
            self.assertTrue(res_r2["all_rounds_complete"])


if __name__ == "__main__":
    unittest.main()
