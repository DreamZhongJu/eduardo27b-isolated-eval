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
        "status": st, "rc": 2, "draft_calls": 0, "solve_calls": 0, "calls": 0, "failures": 0,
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
            log_p = _write_prior_snap_and_proof(leg, "s1", last_line="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=50\nPROGRESS_STAGE round=1 stage=verify_http done=4/12 elapsed_s=60\nPROGRESS_STAGE round=1 stage=verify done=4/12 elapsed_s=61")
            (leg / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
                "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24",
                "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2,
                "draft_calls": 8, "solve_calls": 4, "calls": 12, "failures": 0,
            }), encoding="utf-8")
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
            # Legacy verify_http stop MUST have 0 judged rows / 0 tickets (Inbox #70; v2 partial tickets tested separately!)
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
            # medium|1 ran all 3 fresh vote slots (151, 1160, 2169)
            self.assertIn(151, judge_seeds)
            self.assertIn(1160, judge_seeds)
            self.assertIn(2169, judge_seeds)
            self.assertTrue((r_out / "round_1/legacy_terminals_r1.jsonl").is_file())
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

    def test_inbox68_both_verify_http_and_verify_prefix_closure_and_corrupt_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])
            cdir = _make_calib(root)
            jobs = _plan_round_drafts(
                [_single_row("s1")], round_idx=1,
                band_by_sid={"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
                previous_by_sid={"s1": []},
            )
            dfn = _draft_payloads()
            draft_rows = [{
                "draft_key": jb["draft_key"], "round_idx": 1, "version": jb["version"],
                "version_order": jb["version_order"], "order_idx": jb["order_idx"], "source_id": "s1",
                "example_band": "5-11", "example_band_source": "paper_public_16",
                "target_difficulty": jb["target_difficulty"], "route": jb["route"], "length": jb["length"],
                "chain_id": jb["chain_id"], "slot_idx": jb["slot_idx"],
                "raw_draft": dfn(jb["prompt"], seed=50000 + 10000 + jb["global_draft_idx"] * 31),
                "calls": 1, "tech_failures": 0, "fatal_error": "",
            } for jb in jobs]

            def _mk_case(name: str, *, log_lines: str, ver_rows: list, diag_solve_calls: int = 2, rc_shell: str = "rc_shell: 2", bad_json: bool = False):
                pdir = root / name
                _write_prior_snap_and_proof(pdir, "s1", last_line="x")
                _wjl(pdir / "round_1/drafts_r1.jsonl", draft_rows)
                if bad_json:
                    (pdir / "round_1/verified_r1.jsonl").write_text("{corrupt_json\n", encoding="utf-8")
                else:
                    _wjl(pdir / "round_1/verified_r1.jsonl", ver_rows)
                (pdir / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
                    "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24",
                    "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2,
                    "draft_calls": 8, "solve_calls": diag_solve_calls, "calls": 8 + diag_solve_calls, "failures": 0,
                }), encoding="utf-8")
                lp = pdir / "prior.log"
                lp.write_text(f"{log_lines}\nstatus: T092_FILL_R1_PARTIAL_BUDGET\n{rc_shell}\n", encoding="utf-8")
                return pdir, lp

            good_2 = [
                {"cand_key": "r1|v1|s1|easy|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_0", "pos_idx": 0, "status": "verify_unverified", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|easy|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_1", "pos_idx": 1, "status": "verified_ready_for_judge", "homework_solution": GOOD_HW_SOL, "solve_calls": 1, "tech_failures": 0},
            ]
            # 1) Valid BOTH verify_http=2/12 AND verify=2/12 -> PASSES read-only audit!
            p_ok, l_ok = _mk_case("ok_both", log_lines="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=2/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=2/12 elapsed_s=3", ver_rows=good_2, diag_solve_calls=2)
            aud = audit_prior_run(prior_run_dir=p_ok, prior_log_path=l_ok, single_hw_path=sng)
            self.assertEqual(aud["status"], "PRIOR_AUDIT_OK")

            # 2) Mismatch verify_http=2/12 vs verify=1/12 -> MUST STOP!
            p_mm, l_mm = _mk_case("mm_both", log_lines="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=2/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=1/12 elapsed_s=3", ver_rows=good_2)
            with self.assertRaises(SecurityBoundaryError):
                audit_prior_run(prior_run_dir=p_mm, prior_log_path=l_mm, single_hw_path=sng)

            # 3) Prefix hole (only item 1 present, missing item 0) -> MUST STOP!
            p_hole, l_hole = _mk_case("hole", log_lines="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=2/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=2/12 elapsed_s=3", ver_rows=[good_2[1]], diag_solve_calls=1)
            with self.assertRaises(SecurityBoundaryError):
                audit_prior_run(prior_run_dir=p_hole, prior_log_path=l_hole, single_hw_path=sng)

            # 4) Out-of-range extra item (item 2 present when K=2) -> MUST STOP!
            extra_3 = good_2 + [{"cand_key": "r1|v1|s1|medium|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_medium_0", "pos_idx": 2, "status": "verify_unverified", "homework_solution": "", "solve_calls": 1, "tech_failures": 0}]
            p_ex, l_ex = _mk_case("extra", log_lines="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=2/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=2/12 elapsed_s=3", ver_rows=extra_3, diag_solve_calls=3)
            with self.assertRaises(SecurityBoundaryError):
                audit_prior_run(prior_run_dir=p_ex, prior_log_path=l_ex, single_hw_path=sng)

            # 5) diag.solve_calls mismatch -> MUST STOP!
            p_sc, l_sc = _mk_case("sc_mis", log_lines="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=2/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=2/12 elapsed_s=3", ver_rows=good_2, diag_solve_calls=5)
            with self.assertRaises(SecurityBoundaryError):
                audit_prior_run(prior_run_dir=p_sc, prior_log_path=l_sc, single_hw_path=sng)

            # 6) Missing rc_shell: 2 -> MUST STOP!
            p_rc, l_rc = _mk_case("no_rc2", log_lines="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=2/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=2/12 elapsed_s=3", ver_rows=good_2, rc_shell="rc_shell: 1")
            with self.assertRaises(SecurityBoundaryError):
                audit_prior_run(prior_run_dir=p_rc, prior_log_path=l_rc, single_hw_path=sng)

            # 7) Corrupted JSONL -> MUST RAISE JSONDecodeError!
            p_cj, l_cj = _mk_case("bad_json", log_lines="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=2/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=2/12 elapsed_s=3", ver_rows=[], bad_json=True)
            with self.assertRaises(json.JSONDecodeError):
                audit_prior_run(prior_run_dir=p_cj, prior_log_path=l_cj, single_hw_path=sng)

            # 8) Early stop in draft (4/8 drafted, 0 verify_http, verify done=0/N) -> PASSES!
            p_dr = root / "early_draft"
            _write_prior_snap_and_proof(p_dr, "s1", last_line="x")
            _wjl(p_dr / "round_1/drafts_r1.jsonl", draft_rows[:4])
            (p_dr / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
                "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24",
                "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2,
                "draft_calls": 4, "solve_calls": 0, "calls": 4, "failures": 0,
            }), encoding="utf-8")
            l_dr = p_dr / "prior.log"
            l_dr.write_text("PROGRESS_STAGE round=1 stage=draft done=4/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify done=0/4 elapsed_s=1\nstatus: T092_FILL_R1_PARTIAL_BUDGET\nrc_shell: 2\n", encoding="utf-8")
            aud_dr = audit_prior_run(prior_run_dir=p_dr, prior_log_path=l_dr, single_hw_path=sng)
            self.assertEqual(aud_dr["recoverable_drafts"], 4)
            # Draft stop with verify done=0/4 MUST still reject draft_calls mismatch!
            (p_dr / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
                "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24",
                "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2,
                "draft_calls": 99, "solve_calls": 0, "calls": 99, "failures": 0,
            }), encoding="utf-8")
            with self.assertRaisesRegex(SecurityBoundaryError, "draft_calls_mismatch"):
                audit_prior_run(prior_run_dir=p_dr, prior_log_path=l_dr, single_hw_path=sng)

    def test_inbox70_consecutive_budget_stops_preserves_terminals_and_tickets(self) -> None:
        from unittest import mock
        import t092_homework_screen.t092_fill_single84_v2 as v2mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])
            jobs = _plan_round_drafts(
                [_single_row("s1")], round_idx=1,
                band_by_sid={"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
                previous_by_sid={"s1": []},
            )
            dfn = _draft_payloads()
            draft_rows = [{
                "draft_key": jb["draft_key"], "round_idx": 1, "version": jb["version"],
                "version_order": jb["version_order"], "order_idx": jb["order_idx"], "source_id": "s1",
                "example_band": "5-11", "example_band_source": "paper_public_16",
                "target_difficulty": jb["target_difficulty"], "route": jb["route"], "length": jb["length"],
                "chain_id": jb["chain_id"], "slot_idx": jb["slot_idx"],
                "raw_draft": "" if i == 5 else dfn(jb["prompt"], seed=50000 + 10000 + jb["global_draft_idx"] * 31),
                "calls": 1, "tech_failures": 0, "fatal_error": "",
            } for i, jb in enumerate(jobs)]

            # Batch 1: legacy stop at verify_http=4/12 (3 no-body terminals + 1 verified_ready_for_judge, 0 judged)
            b1 = root / "b1_leg"
            log1 = _write_prior_snap_and_proof(
                b1, "s1",
                last_line="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=10\nPROGRESS_STAGE round=1 stage=verify_http done=4/12 elapsed_s=20\nPROGRESS_STAGE round=1 stage=verify done=4/12 elapsed_s=21",
            )
            _wjl(b1 / "round_1/drafts_r1.jsonl", draft_rows)
            _wjl(b1 / "round_1/verified_r1.jsonl", [
                {"cand_key": "r1|v1|s1|easy|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_0", "pos_idx": 0, "status": "verify_unverified", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|easy|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_1", "pos_idx": 1, "status": "verify_parse_empty", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|medium|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_medium_0", "pos_idx": 2, "status": "verify_answer_only", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|medium|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_medium_1", "pos_idx": 3, "status": "verified_ready_for_judge", "homework_solution": GOOD_HW_SOL, "solve_calls": 1, "tech_failures": 0},
            ])
            (b1 / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
                "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24",
                "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2,
                "draft_calls": 8, "solve_calls": 4, "calls": 12, "failures": 0,
            }), encoding="utf-8")

            # Batch 2: solves the 7 genuinely missing items, then hits budget RIGHT INSIDE Stage 2B replay!
            solve_b2 = {"n": 0}
            def _solve_b2(p, seed=None):
                solve_b2["n"] += 1
                return GOOD_HW_SOL
            orig_cb = v2mod._check_budget
            cb_calls = {"n": 0}
            def _budget_hit_in_stage2b(**kw):
                cb_calls["n"] += 1
                # Calls: 1(before draft) + 1(before solve) + 4*2(4 waves of gw=2 for 7 solves) = 10 before Stage 2B;
                # trigger right inside Stage 2B after replaying pos 0..1 so pos 2 (verify_answer_only) & pos 3 (verified_ready_for_judge) hit budget!
                if cb_calls["n"] >= 13:
                    return True, "simulated_stage2b_budget_hit", 900.0
                return orig_cb(**kw)

            b2 = root / "b2_hit2b"
            with mock.patch.object(v2mod, "_check_budget", side_effect=_budget_hit_in_stage2b):
                res2 = run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=b2, prior_run_dir=b1, prior_log_path=log1, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b2_must_not_redraw")),
                    solve_fn=_solve_b2,
                    judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b2_must_not_judge_after_budget")),
                    verify_fn=lambda s, a: True, require_math_verify=False,
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                    gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
                )
            self.assertEqual(res2["rc"], 2)
            self.assertEqual(solve_b2["n"], 7)
            self.assertFalse(res2["formal_handoff_written"])
            diag2 = json.loads((b2 / "round_1/fill_r1_diag_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(diag2["reconcile_ok"])
            self.assertGreater(diag2["deferred_replay_items"], 0)
            lt_p = b2 / "round_1/legacy_terminals_r1.jsonl"
            self.assertTrue(lt_p.is_file())
            lt_rows = {r["cand_key"]: r for r in [json.loads(l) for l in lt_p.read_text(encoding="utf-8").splitlines() if l.strip()]}
            self.assertEqual(set(lt_rows.keys()), {"r1|v1|s1|easy|0", "r1|v1|s1|easy|1", "r1|v1|s1|medium|0", "r1|v1|s1|medium|1"})
            self.assertEqual(lt_rows["r1|v1|s1|medium|0"]["raw_source"], "legacy_verified")
            ver2 = {r["cand_key"]: r for r in [json.loads(l) for l in (b2 / "round_1/verified_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
            # Prior terminals MUST NOT be overwritten with solver_pending_budget!
            self.assertEqual(ver2["r1|v1|s1|medium|0"]["status"], "verify_answer_only")
            self.assertEqual(ver2["r1|v1|s1|medium|1"]["status"], "verified_ready_for_judge")
            self.assertTrue(ver2["r1|v1|s1|medium|1"]["answer_verified"])
            self.assertEqual(ver2["r1|v1|s1|medium|1"]["homework_solution"], GOOD_HW_SOL)
            self.assertTrue(ver2["r1|v1|s1|medium|1"]["replay_deferred_budget"])
            # Also attach 2 v2 partial tickets on medium|1 (simulating an earlier v2 judge wave before Stage 2B stop)
            log2 = b2 / "b2.log"
            log2.write_text("PROGRESS_V2 round=1 stage=solve done=8/11 new_elapsed_s=2\nstatus: T092_FILL_V2_R1_PARTIAL_BUDGET\nrc_shell: 2\n", encoding="utf-8")
            _wjl(b2 / "round_1/vote_tickets_r1.jsonl", [
                {"cand_key": "r1|v1|s1|medium|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_medium_1", "pos_idx": 3, "bound_solution": GOOD_HW_SOL, "ticket_id": "t0", "v_idx": 0, "attempt": 0, "seed": 151, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
                {"cand_key": "r1|v1|s1|medium|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_medium_1", "pos_idx": 3, "bound_solution": GOOD_HW_SOL, "ticket_id": "t1", "v_idx": 1, "attempt": 0, "seed": 151 + 1009, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
            ])

            # Batch 3: imports Batch 2 -> ZERO re-draws, ZERO re-solves, ZERO re-votes on v0/v1 (only v2=2169 called)!
            judge_seeds_b3 = []
            b3 = root / "b3_done"
            res3 = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b3, prior_run_dir=b2, prior_log_path=log2, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b3_must_not_redraw")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b3_must_not_resolve")),
                judge_fn=lambda p, seed=None: (judge_seeds_b3.append(seed) or 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'),
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res3["rc"], 0)
            self.assertTrue(res3["formal_handoff_written"])
            sum3 = json.loads((b3 / "round_1/fill_r1_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(sum3["new_batch_calls"]["draft"], 0)
            self.assertEqual(sum3["new_batch_calls"]["solve"], 0)
            self.assertEqual(sum3["deferred_replay_items"], 0)
            self.assertIn(2169, judge_seeds_b3)
            self.assertNotIn(151, judge_seeds_b3)
            self.assertNotIn(1160, judge_seeds_b3)

    def test_inbox70_v1_cross_reject_clean_done_manifest_and_legacy_judge_group(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])
            jobs = _plan_round_drafts(
                [_single_row("s1")], round_idx=1,
                band_by_sid={"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
                previous_by_sid={"s1": []},
            )
            dfn = _draft_payloads()
            draft_rows = [{
                "draft_key": jb["draft_key"], "round_idx": 1, "version": jb["version"],
                "version_order": jb["version_order"], "order_idx": jb["order_idx"], "source_id": "s1",
                "example_band": "5-11", "example_band_source": "paper_public_16",
                "target_difficulty": jb["target_difficulty"], "route": jb["route"], "length": jb["length"],
                "chain_id": jb["chain_id"], "slot_idx": jb["slot_idx"],
                "raw_draft": dfn(jb["prompt"], seed=50000 + 10000 + jb["global_draft_idx"] * 31),
                "calls": 1, "tech_failures": 0, "fatal_error": "",
            } for jb in jobs]

            # 1) v1 rejected_duplicate_existing_or_dev_or_main_exam un-rejected (distinct text) -> SecurityBoundaryError!
            p_v1dup = root / "v1_dup_lost"
            log_v1 = _write_prior_snap_and_proof(
                p_v1dup, "s1",
                last_line="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=2/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=2/12 elapsed_s=3",
            )
            _wjl(p_v1dup / "round_1/drafts_r1.jsonl", draft_rows)
            _wjl(p_v1dup / "round_1/verified_r1.jsonl", [
                {"cand_key": "r1|v1|s1|easy|0", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_0", "pos_idx": 0, "status": "verify_unverified", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|easy|1", "source_id": "s1", "homework_id": "fill_r1_v1_s1_easy_1", "pos_idx": 1, "status": "rejected_duplicate_existing_or_dev_or_main_exam", "homework_solution": "", "solve_calls": 0, "tech_failures": 0},
            ])
            (p_v1dup / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
                "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24",
                "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2,
                "draft_calls": 8, "solve_calls": 1, "calls": 9, "failures": 0,
            }), encoding="utf-8")
            with self.assertRaisesRegex(SecurityBoundaryError, "legacy_body_lost_after_prior_change"):
                run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "r_v1_dup_fail", prior_run_dir=p_v1dup, prior_log_path=log_v1, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: GOOD_HW_SOL, judge_fn=lambda *a, **k: "",
                    verify_fn=lambda s, a: True, require_math_verify=False,
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                )

            # 2) clean_done Round 1 missing j002_train_new_paired_r1.jsonl OR judged_r1.jsonl -> fail BEFORE any request!
            p0 = root / "p0_seed"
            log0 = _write_prior_snap_and_proof(p0, "s1", legacy=False)
            r1_ok = root / "r1_full"
            res_ok = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=r1_ok, prior_run_dir=p0, prior_log_path=log0, confirm_prior_stopped=True,
                draft_fn=_draft_payloads(), solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"A","failing_step":"","copy_works":true}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res_ok["rc"], 0)
            for missing_fn in ("j002_train_new_paired_r1.jsonl", "judged_r1.jsonl"):
                p_miss = root / f"r1_miss_{missing_fn}"
                (p_miss / "round_1").mkdir(parents=True, exist_ok=True)
                (p_miss / "band_snapshot_frozen.json").write_text((r1_ok / "band_snapshot_frozen.json").read_text(encoding="utf-8"), encoding="utf-8")
                for fp in (r1_ok / "round_1").iterdir():
                    if fp.name != missing_fn:
                        (p_miss / "round_1" / fp.name).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")
                with self.assertRaisesRegex(SecurityBoundaryError, "missing_clean_done_artifact"):
                    run_fill_single84_v2(
                        single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                        prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                        run_dir=root / f"out_miss_{missing_fn}", prior_run_dir=p_miss, confirm_prior_stopped=True,
                        draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must_not_call_draft")),
                        solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must_not_call_solve")),
                        judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must_not_call_judge")),
                        expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                    )

            # 3) Legacy judge stop: valid 3-vote group w/ parse retry PASSES; missing v2 / no judge log / overall mismatch FAIL!
            from t092_homework_screen.t092_fill_single84_v2 import _expand_candidates_fixed_pos
            all_cands = _expand_candidates_fixed_pos(jobs, {r["draft_key"]: r for r in draft_rows}, 1)
            all_keys = [(c["cand_key"], c["homework_id"]) for c in all_cands]
            ver_12 = [{"cand_key": ck, "source_id": "s1", "homework_id": hid, "pos_idx": i, "status": "verified_ready_for_judge", "homework_solution": GOOD_HW_SOL, "solve_calls": 1, "tech_failures": 0} for i, (ck, hid) in enumerate(all_keys)]
            tks_4 = [
                {"ticket_id": "t0a", "v_idx": 0, "attempt": 0, "seed": 100, "parse_ok": False, "valid": False, "label": None, "copy_works": None, "failing_step": "", "reason": "bad", "response_text": "unparsed garbage"},
                {"ticket_id": "t0b", "v_idx": 0, "attempt": 1, "seed": 100 + 9176, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
                {"ticket_id": "t1", "v_idx": 1, "attempt": 0, "seed": 100 + 1009, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
                {"ticket_id": "t2", "v_idx": 2, "attempt": 0, "seed": 100 + 2018, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
            ]
            def _mk_leg_judge(name: str, *, tks: list, jlog: str, overall_calls: int | None = None):
                pd = root / name
                _write_prior_snap_and_proof(pd, "s1", last_line="x")
                _wjl(pd / "round_1/drafts_r1.jsonl", draft_rows)
                _wjl(pd / "round_1/verified_r1.jsonl", ver_12)
                _wjl(pd / "round_1/judged_r1.jsonl", [
                    {"cand_key": all_keys[0][0], "source_id": "s1", "homework_id": all_keys[0][1], "pos_idx": 0, "prefilter_hit": False, "calls": len(tks), "vote_tickets": tks},
                    {"cand_key": all_keys[1][0], "source_id": "s1", "homework_id": all_keys[1][1], "pos_idx": 1, "prefilter_hit": True, "calls": 0, "vote_tickets": []},
                ])
                (pd / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
                    "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24",
                    "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2,
                    "draft_calls": 8, "solve_calls": 12, "calls": 20 + len(tks), "failures": 0,
                    "vote_accounting": {"calls": len(tks), "retries": 1 if len(tks) == 4 else 0},
                }), encoding="utf-8")
                if overall_calls is not None:
                    (pd / "fill_overall_summary.json").write_text(json.dumps({
                        "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2, "rounds_executed": 1, "calls": overall_calls,
                    }), encoding="utf-8")
                lp = pd / "prior.log"
                lp.write_text(f"{jlog}\nstatus: T092_FILL_R1_PARTIAL_BUDGET\nrc_shell: 2\n", encoding="utf-8")
                return pd, lp

            jlog_ok = "PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=12/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=12/12 elapsed_s=3\nPROGRESS_STAGE round=1 stage=judge done=2/12 elapsed_s=4"
            pj_ok, lj_ok = _mk_leg_judge("lj_ok", tks=tks_4, jlog=jlog_ok, overall_calls=24)
            self.assertEqual(audit_prior_run(prior_run_dir=pj_ok, prior_log_path=lj_ok, single_hw_path=sng)["status"], "PRIOR_AUDIT_OK")

            pj_missv2, lj_missv2 = _mk_leg_judge("lj_missv2", tks=tks_4[:3], jlog=jlog_ok)
            with self.assertRaisesRegex(SecurityBoundaryError, "legacy_judge_incomplete_vote_slot"):
                audit_prior_run(prior_run_dir=pj_missv2, prior_log_path=lj_missv2, single_hw_path=sng)

            pj_nolog, lj_nolog = _mk_leg_judge("lj_nolog", tks=tks_4, jlog="PROGRESS_STAGE round=1 stage=draft done=8/8 elapsed_s=1\nPROGRESS_STAGE round=1 stage=verify_http done=12/12 elapsed_s=2\nPROGRESS_STAGE round=1 stage=verify done=12/12 elapsed_s=3")
            with self.assertRaisesRegex(SecurityBoundaryError, "unexpected_judge_data_without_judge_stage_log"):
                audit_prior_run(prior_run_dir=pj_nolog, prior_log_path=lj_nolog, single_hw_path=sng)

            pj_ovbad, lj_ovbad = _mk_leg_judge("lj_ovbad", tks=tks_4, jlog=jlog_ok, overall_calls=999)
            with self.assertRaisesRegex(SecurityBoundaryError, "overall_calls_mismatch"):
                audit_prior_run(prior_run_dir=pj_ovbad, prior_log_path=lj_ovbad, single_hw_path=sng)

            # Prefilter row carrying unexpected vote_tickets MUST fail closed!
            pj_pf, lj_pf = _mk_leg_judge("lj_pf", tks=tks_4, jlog=jlog_ok)
            _wjl(pj_pf / "round_1/judged_r1.jsonl", [
                {"cand_key": all_keys[0][0], "source_id": "s1", "homework_id": all_keys[0][1], "pos_idx": 0, "prefilter_hit": False, "calls": len(tks_4), "vote_tickets": tks_4},
                {"cand_key": all_keys[1][0], "source_id": "s1", "homework_id": all_keys[1][1], "pos_idx": 1, "prefilter_hit": True, "calls": 0, "vote_tickets": [{"ticket_id": "bogus", "v_idx": 0, "attempt": 0}]},
            ])
            with self.assertRaisesRegex(SecurityBoundaryError, "legacy_judge_unexpected_calls_nonverified"):
                audit_prior_run(prior_run_dir=pj_pf, prior_log_path=lj_pf, single_hw_path=sng)


if __name__ == "__main__":
    unittest.main()
