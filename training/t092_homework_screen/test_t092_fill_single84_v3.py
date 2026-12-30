"""Synthetic regression tests for standalone backup `t092_fill_single84_v3.py` (Inbox #74 / Review line 209)."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import t092_homework_screen.t092_fill_single84_v3 as v3mod
from t092_homework_screen.t092_core import SecurityBoundaryError
from t092_homework_screen.t092_fill_single84_v3 import run_fill_single84_v3

GOOD_EX = "A store sells pens for 3 dollars each and notebooks for 5 dollars each. Total 12 items cost 46 dollars. How many notebooks?"
GOOD_EX_SOL = "Step 1: x + y = 12 and 3x + 5y = 46. Step 2: 2y = 10 so y = 5. Answer: \\boxed{5}."
GOOD_HW_SOL = "Step 1: Set up the reversed equation cleanly. Step 2: Solve carefully. Answer: \\boxed{7}."
ALT_HW_SOL = "Step 1: Alternative valid method. Step 2: Result is still 7. Answer: \\boxed{7}."
LOCKED_V1_TPL = (
    "Compare example and homework.\n"
    "[EXAMPLE] {example}\n[EXAMPLE SOLUTION] {example_solution}\n"
    "[HOMEWORK] {homework}\n[HOMEWORK SOLUTION] {homework_solution}\n"
)


def _wjl(p: Path, rows: list) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return p


def _make_calib(root: Path) -> Path:
    cdir = root / "calib"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "calib_prompt_frozen.txt").write_text(LOCKED_V1_TPL, encoding="utf-8")
    (cdir / "calib_lock.json").write_text(json.dumps({
        "passed": True, "is_mock": False, "is_smoke": False, "prompt_version": "v1",
        "prompt_snapshot_file": "calib_prompt_frozen.txt", "expected_denom": 94, "min_pass": 85,
        "author_ab": 86, "mismatch_e": 88,
    }), encoding="utf-8")
    return cdir


def _single_row(sid: str = "s1") -> dict:
    return {
        "run_batch_id": "2c8d82b4ae574b24", "source_id": sid, "split": "train",
        "source_problem": GOOD_EX, "source_answer": "5", "source_solution": GOOD_EX_SOL,
        "homeworks": [{
            "homework_id": f"slot1_{sid}", "problem": f"Existing far homework for {sid}.",
            "solution": GOOD_HW_SOL, "answer": "7", "grade_label": "C",
            "source_type": "self_built", "origin": "self_generated", "is_old_reused": True,
        }],
    }


def _two_row(sid: str = "p0") -> dict:
    return {
        "run_batch_id": "2c8d82b4ae574b24", "source_id": sid, "split": "train",
        "source_problem": GOOD_EX, "source_answer": "5", "source_solution": GOOD_EX_SOL,
        "homeworks": [
            {"homework_id": f"orig1_{sid}", "problem": f"Orig1 {sid}", "solution": GOOD_HW_SOL, "answer": "7", "grade_label": "C", "source_type": "self_built", "origin": "self_generated"},
            {"homework_id": f"orig2_{sid}", "problem": f"Orig2 {sid}", "solution": GOOD_HW_SOL, "answer": "7", "grade_label": "D", "source_type": "self_built", "origin": "supplement_self_generated"},
        ],
    }


def _mk_seed_prior(pdir: Path) -> Path:
    (pdir / "round_1").mkdir(parents=True, exist_ok=True)
    now = time.time()
    (pdir / "band_snapshot_frozen.json").write_text(json.dumps({
        "source_batch_id": "2c8d82b4ae574b24", "batch_started_epoch": now - 60, "batch_finished_epoch": now - 10,
        "our_16_stats": {"accepted_complete_16": 0, "skipped_incomplete": 0},
        "band_by_sid": {"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
    }), encoding="utf-8")
    (pdir / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
        "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24",
        "status": "T092_FILL_R1_PARTIAL_BUDGET", "rc": 2, "draft_calls": 0, "solve_calls": 0, "calls": 0, "failures": 0,
    }), encoding="utf-8")
    lp = pdir / "prior.log"
    lp.write_text("status: T092_FILL_R1_PARTIAL_BUDGET\nrc_shell: 2\n", encoding="utf-8")
    return lp


def _draft_fn(prompt: str, *, seed=None) -> str:
    if "LENGTH for this chain:" in prompt:
        ln = "short" if "LENGTH for this chain: short" in prompt else "long"
        return json.dumps({
            "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "new_task": "nt",
            "where_copying_fails": "step 1", "length": ln,
            "chain": [
                {"depth": 1, "problem": f"V3_CH1_{ln}_{seed} distinct.", "reasoning_steps": ["a"], "solution": GOOD_HW_SOL, "answer": "7"},
                {"depth": 2, "problem": f"V3_CH2_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b"], "solution": GOOD_HW_SOL, "answer": "7"},
                {"depth": 3, "problem": f"V3_CH3_{ln}_{seed} distinct.", "reasoning_steps": ["a", "b", "c"], "solution": GOOD_HW_SOL, "answer": "7"},
            ], "reason": "ok",
        })
    return json.dumps({
        "status": "ok", "core_concept": "linear", "example_key_steps": ["eq"], "changed_step": "rev",
        "where_copying_fails": "step 2", "problem": f"V3_V1_{seed} distinct.", "solution": GOOD_HW_SOL, "answer": "7", "reason": "ok",
    })


def _write_v3_log(pdir: Path, res: dict, extra: str = "") -> Path:
    lp = pdir / "run.log"
    lp.write_text(f"{extra}status: {res['status']}\nrc_shell: {res['rc']}\n", encoding="utf-8")
    return lp


class TestT092FillSingle84V3(unittest.TestCase):
    def test_real_two_consecutive_timeouts_carry_original_tickets_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row()])
            sng = _wjl(root / "sng.jsonl", [_single_row()])
            p0 = root / "p0"
            lp0 = _mk_seed_prior(p0)

            # Batch 1: genuinely drafts, solves, AND issues real judge tickets -> stops on budget inside Stage 3!
            b1_seeds = []
            b1_hit = {"v": False}
            orig_cb = v3mod._check_budget
            def _j1(p, seed=None):
                b1_seeds.append(seed)
                if len(b1_seeds) >= 4:  # Persisted 1 full item (3 votes) + 1 ticket of next item!
                    b1_hit["v"] = True
                return 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'
            def _cb1(**kw):
                return (True, "sim_b1_judge_stop", 10.0) if b1_hit["v"] else orig_cb(**kw)

            b1 = root / "b1"
            with mock.patch.object(v3mod, "_check_budget", side_effect=_cb1):
                r1 = run_fill_single84_v3(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=b1, prior_run_dir=p0, prior_log_path=lp0, confirm_prior_stopped=True,
                    draft_fn=_draft_fn, solve_fn=lambda p, seed=None: GOOD_HW_SOL, judge_fn=_j1,
                    verify_fn=lambda s, a: True, require_math_verify=False,
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                    gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
                )
            self.assertEqual(r1["rc"], 2)
            self.assertGreaterEqual(len(b1_seeds), 4)
            self.assertTrue((b1 / "round_1/vote_tickets_r1.jsonl").is_file())
            lp1 = _write_v3_log(b1, r1)

            # Batch 2: carries Batch 1's REAL tickets straight from Batch 1 -> hits budget a 2nd time inside Stage 2B!
            b2_hit = {"n": 0}
            def _cb2(**kw):
                b2_hit["n"] += 1
                return (True, "sim_b2_stage2b_stop", 20.0) if b2_hit["n"] >= 5 else orig_cb(**kw)

            b2 = root / "b2"
            with mock.patch.object(v3mod, "_check_budget", side_effect=_cb2):
                r2 = run_fill_single84_v3(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=b2, prior_run_dir=b1, prior_log_path=lp1, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b2_no_redraw")),
                    solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b2_no_resolve")),
                    judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b2_no_rejudge")),
                    verify_fn=lambda s, a: True, require_math_verify=False,
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                    gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
                )
            self.assertEqual(r2["rc"], 2)
            self.assertTrue((b2 / "round_1/legacy_terminals_r1.jsonl").is_file())
            self.assertTrue((b2 / "round_1/vote_tickets_r1.jsonl").is_file())
            lp2 = _write_v3_log(b2, r2)

            # Batch 3: finishes cleanly -> ZERO re-draws, ZERO re-solves, ZERO re-votes on ANY Batch 1 seed!
            b3_seeds = []
            b3 = root / "b3"
            r3 = run_fill_single84_v3(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b3, prior_run_dir=b2, prior_log_path=lp2, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b3_no_redraw")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b3_no_resolve")),
                judge_fn=lambda p, seed=None: (b3_seeds.append(seed) or 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'),
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(r3["rc"], 0)
            self.assertTrue(r3["formal_handoff_written"])
            self.assertEqual(set(b1_seeds) & set(b3_seeds), set())

    def test_clean_done_pre_request_full_closure_and_zero_pending(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row()])
            sng = _wjl(root / "sng.jsonl", [_single_row()])
            p0 = root / "p0"
            lp0 = _mk_seed_prior(p0)

            b1 = root / "b1_done"
            r1 = run_fill_single84_v3(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b1, prior_run_dir=p0, prior_log_path=lp0, confirm_prior_stopped=True,
                draft_fn=_draft_fn, solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"A","failing_step":"","copy_works":true}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(r1["rc"], 0)

            # Tamper 1: drop 1 draft from drafts_r1.jsonl -> MUST fail BEFORE any call!
            import shutil
            p_miss_d = root / "p_miss_d"
            shutil.copytree(b1, p_miss_d)
            dlines = (p_miss_d / "round_1/drafts_r1.jsonl").read_text(encoding="utf-8").splitlines()
            (p_miss_d / "round_1/drafts_r1.jsonl").write_text("\n".join(dlines[:-1]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SecurityBoundaryError, "clean_done_round_incomplete_drafts"):
                run_fill_single84_v3(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "o_miss_d", prior_run_dir=p_miss_d, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_call")),
                    solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_call")),
                    judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_call")),
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                )

            # Tamper 2: drop 1 vote ticket from judged_r1.jsonl -> MUST fail BEFORE any call!
            p_miss_v = root / "p_miss_v"
            shutil.copytree(b1, p_miss_v)
            jrows = [json.loads(l) for l in (p_miss_v / "round_1/judged_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            for jr in jrows:
                if jr.get("vote_tickets"):
                    jr["vote_tickets"] = jr["vote_tickets"][:-1]
                    break
            _wjl(p_miss_v / "round_1/judged_r1.jsonl", jrows)
            with self.assertRaisesRegex(SecurityBoundaryError, "clean_done_round_missing_vote_slot"):
                run_fill_single84_v3(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "o_miss_v", prior_run_dir=p_miss_v, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_call")),
                    solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_call")),
                    judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_call")),
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                )

    def test_pre_judge_replay_status_and_solution_conflict_stop_zero_votes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row()])
            sng = _wjl(root / "sng.jsonl", [_single_row()])
            p0 = root / "p0"
            lp0 = _mk_seed_prior(p0)

            b1 = root / "b1"
            r1 = run_fill_single84_v3(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b1, prior_run_dir=p0, prior_log_path=lp0, confirm_prior_stopped=True,
                draft_fn=_draft_fn, solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(r1["rc"], 0)
            # Tamper legacy_terminals status to contradict replay -> MUST fail BEFORE any judge_fn call!
            import shutil
            p_cf = root / "p_cf"
            shutil.copytree(b1, p_cf)
            (p_cf / "round_1/fill_r1_summary.json").unlink()
            if (p_cf / "fill_overall_summary.json").exists():
                (p_cf / "fill_overall_summary.json").unlink()
            (p_cf / "round_1/fill_r1_diag_summary.json").write_text(json.dumps({
                "round_idx": 1, "source_batch_id": "2c8d82b4ae574b24", "status": "T092_FILL_V2_R1_PARTIAL_BUDGET",
                "rc": 2, "draft_calls": 8, "solve_calls": 12, "calls": 20, "failures": 0,
            }), encoding="utf-8")
            # Remove fill_overall_summary & make verified_r1 pos 0 say verify_unverified while raw_solves has GOOD_HW_SOL
            # Wait: verify pos 0 with raw_solves present returns verified_ready_for_judge -> status conflict BEFORE judge_fn!
            vrows = [json.loads(l) for l in (p_cf / "round_1/verified_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            vrows[0]["status"] = "verified_ready_for_judge"
            vrows[0]["homework_solution"] = GOOD_HW_SOL
            _wjl(p_cf / "round_1/verified_r1.jsonl", vrows)
            lp_cf = p_cf / "cf.log"
            lp_cf.write_text("status: T092_FILL_V2_R1_PARTIAL_BUDGET\nrc_shell: 2\n", encoding="utf-8")
            (p_cf / "round_1/vote_tickets_r1.jsonl").unlink()
            (p_cf / "round_1/judged_r1.jsonl").unlink()
            # 1) Status conflict: replay flips pos 0 from verified_ready_for_judge -> verify_unverified!
            with self.assertRaisesRegex(SecurityBoundaryError, "replay_status_conflict_before_judge"):
                with mock.patch.object(v3mod, "validate_and_verify_skill_v2_draft", return_value={"status": "verify_unverified", "homework_solution": "", "tech_failures": 0}):
                    run_fill_single84_v3(
                        single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                        prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                        run_dir=root / "o_cf_st", prior_run_dir=p_cf, prior_log_path=lp_cf, confirm_prior_stopped=True,
                        draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_draft")),
                        solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_solve")),
                        judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_judge")),
                        verify_fn=lambda s, a: True, require_math_verify=False,
                        expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                    )
            # 2) Solution conflict: replay keeps verified_ready_for_judge yet returns ALT_HW_SOL!
            with self.assertRaisesRegex(SecurityBoundaryError, "replay_solution_conflict_before_judge"):
                with mock.patch.object(v3mod, "validate_and_verify_skill_v2_draft", return_value={"status": "verified_ready_for_judge", "homework_solution": ALT_HW_SOL, "tech_failures": 0}):
                    run_fill_single84_v3(
                        single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                        prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                        run_dir=root / "o_cf_sol", prior_run_dir=p_cf, prior_log_path=lp_cf, confirm_prior_stopped=True,
                        draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_draft")),
                        solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_solve")),
                        judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_judge")),
                        verify_fn=lambda s, a: True, require_math_verify=False,
                        expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                    )

    def test_round2_provenance_preserved_across_r1_stop_and_missing_r2_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row()])
            sng = _wjl(root / "sng.jsonl", [_single_row()])
            p0 = root / "p0"
            lp0 = _mk_seed_prior(p0)

            # Batch 1: R1 finishes (all A) -> enters R2 -> drafts 4/8 in R2 -> hits budget in R2!
            r2_draft_cnt = {"n": 0}
            orig_cb = v3mod._check_budget
            def _d1(p, seed=None):
                if seed and seed >= 70000:
                    r2_draft_cnt["n"] += 1
                return _draft_fn(p, seed=seed)
            def _cb_r2(**kw):
                return (True, "sim_r2_draft_stop", 10.0) if r2_draft_cnt["n"] >= 4 else orig_cb(**kw)

            b1 = root / "b1_r2"
            with mock.patch.object(v3mod, "_check_budget", side_effect=_cb_r2):
                res1 = run_fill_single84_v3(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=b1, prior_run_dir=p0, prior_log_path=lp0, confirm_prior_stopped=True,
                    draft_fn=_d1, solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                    judge_fn=lambda p, seed=None: 'Ok.\n{"label":"A","failing_step":"","copy_works":true}',
                    verify_fn=lambda s, a: True, require_math_verify=False,
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                    gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
                )
            self.assertEqual(res1["rc"], 2)
            self.assertEqual(res1["rounds_executed"], 2)
            self.assertTrue((b1 / "round_2_provenance.json").is_file())
            self.assertTrue((b1 / "round_2/drafts_r2.jsonl").is_file())
            lp1 = _write_v3_log(b1, res1, extra="PROGRESS_V2 round=2 stage=draft done=4/8 new_elapsed_s=2\n")

            # Tamper: deleting round_2 dir when provenance says started -> MUST fail closed!
            import shutil
            p_no_r2 = root / "p_no_r2"
            shutil.copytree(b1, p_no_r2)
            shutil.rmtree(p_no_r2 / "round_2")
            with self.assertRaisesRegex(SecurityBoundaryError, "round_2_evidence_missing_cannot_assume_not_started"):
                run_fill_single84_v3(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "o_no_r2", prior_run_dir=p_no_r2, prior_log_path=lp1, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: "", judge_fn=lambda *a, **k: "",
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                )

            # Batch 2: hits budget DURING Round-1 replay -> MUST preserve round_2 & round_2_provenance.json!
            b2 = root / "b2_r1_stop"
            cb2_cnt = {"n": 0}
            def _cb_b2(**kw):
                cb2_cnt["n"] += 1
                return (True, "sim_r1_stop_with_r2_prov", 15.0) if cb2_cnt["n"] >= 4 else orig_cb(**kw)
            with mock.patch.object(v3mod, "_check_budget", side_effect=_cb_b2):
                res2 = run_fill_single84_v3(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=b2, prior_run_dir=b1, prior_log_path=lp1, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b2_no_draft")),
                    solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b2_no_solve")),
                    judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("b2_no_judge")),
                    verify_fn=lambda s, a: True, require_math_verify=False,
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                    gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
                )
            self.assertEqual(res2["rc"], 2)
            self.assertTrue((b2 / "round_2_provenance.json").is_file())
            self.assertTrue((b2 / "round_2/drafts_r2.jsonl").is_file())
            lp2 = _write_v3_log(b2, res2)

            # Batch 3: imports Batch 2 -> Round 1 = 0 calls, Round 2 resumes from preserved 4 drafts -> ONLY 4 new R2 drafts!
            b3_d_seeds = []
            b3 = root / "b3_r2_done"
            res3 = run_fill_single84_v3(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b3, prior_run_dir=b2, prior_log_path=lp2, confirm_prior_stopped=True,
                draft_fn=lambda p, seed=None: (b3_d_seeds.append(seed) or _draft_fn(p, seed=seed)),
                solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"r2","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=2,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res3["rc"], 0)
            self.assertEqual(res3["rounds_executed"], 2)
            self.assertEqual(res3["total_paired_final"], 2)
            self.assertEqual(len(b3_d_seeds), 4)

    def test_deadline_reserve_margin_stops_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row()])
            sng = _wjl(root / "sng.jsonl", [_single_row()])
            p0 = root / "p0"
            lp0 = _mk_seed_prior(p0)
            res = run_fill_single84_v3(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=root / "dl_out", prior_run_dir=p0, prior_log_path=lp0, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_draft")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_solve")),
                judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_judge")),
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                hard_deadline_epoch=time.time() + 500.0, safety_reserve_seconds=900,
            )
            self.assertEqual(res["rc"], 2)
            self.assertEqual(res["budget_stop_reason"], "hard_deadline_reserve_reached")
            self.assertFalse(res["formal_handoff_written"])


if __name__ == "__main__":
    unittest.main()
