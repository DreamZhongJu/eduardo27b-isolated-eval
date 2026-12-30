"""Synthetic regression tests for `t092_fill_single84_v2.py` (Inbox #61 + #62)."""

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


def _write_prior_snap(pdir: Path, sid: str = "s1", started_offset_s: float = 120.0) -> None:
    pdir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    (pdir / "band_snapshot_frozen.json").write_text(json.dumps({
        "source_batch_id": "2c8d82b4ae574b24",
        "batch_started_epoch": now - started_offset_s,
        "batch_finished_epoch": now - 20.0,
        "our_16_stats": {"accepted_complete_16": 0, "skipped_incomplete": 0},
        "band_by_sid": {sid: {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
    }), encoding="utf-8")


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
    def test_write_ahead_raw_solves_and_zero_resolve_on_next_batch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])
            p0 = root / "prior_0"
            _write_prior_snap(p0, "s1")

            # Batch 1: verifier throws on item 1, AFTER all 12 raw solves are already persisted!
            r1_dir = root / "batch_1"
            solve_cnt = {"n": 0}
            def _solve_count(p, seed=None):
                solve_cnt["n"] += 1
                return GOOD_HW_SOL
            ver_hit = {"n": 0}
            def _ver_boom_once(s, a):
                ver_hit["n"] += 1
                if ver_hit["n"] == 1:
                    raise RuntimeError("math_verify_transient_boom")
                return True

            res1 = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=r1_dir, prior_run_dir=p0, confirm_prior_stopped=True,
                draft_fn=_draft_payloads(), solve_fn=_solve_count,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"changed","copy_works":false}',
                verify_fn=_ver_boom_once, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res1["rc"], 1)
            self.assertFalse(res1["formal_handoff_written"])
            self.assertEqual(solve_cnt["n"], 12)
            raw_p = r1_dir / "round_1/raw_solves_r1.jsonl"
            self.assertTrue(raw_p.exists())
            self.assertEqual(len([l for l in raw_p.read_text(encoding="utf-8").splitlines() if l.strip()]), 12)
            self.assertEqual(os.stat(raw_p).st_mode & 0o777, 0o600)

            # Batch 2 imports batch_1 read-only into fresh dir: 0 drafts, 0 solves, 0 re-judged votes!
            r2_dir = root / "batch_2"
            res2 = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=r2_dir, prior_run_dir=r1_dir, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_redraw")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_resolve_paid_sol")),
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"changed","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=4, judge_concurrency=2, vote_concurrency=1,
            )
            self.assertEqual(res2["rc"], 0)
            self.assertTrue(res2["formal_handoff_written"])
            self.assertEqual(res2["total_paired_final"], 2)
            self.assertGreater(res2["prior_batch_elapsed_s"], 0.0)
            self.assertIn("new_batch_elapsed_s", res2)
            self.assertIn("total_elapsed_s", res2)
            self.assertEqual(res2["concurrency_config"], {"gen": 4, "judge": 2, "vote": 1})
            r1_sum = json.loads((r2_dir / "round_1/fill_r1_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(r1_sum["new_batch_calls"]["draft"], 0)
            self.assertEqual(r1_sum["new_batch_calls"]["solve"], 0)
            self.assertEqual(r1_sum["new_batch_calls"]["judge"], 3)  # ONLY the 1 item whose verifier had failed!

    def test_per_ticket_single_missing_vote_and_pos_idx_replay_from_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])
            legacy = root / "legacy_cc9633a"
            _write_prior_snap(legacy, "s1")
            lr1 = legacy / "round_1"
            dup_txt = "Identical novel parabola intersection problem for v2 replay."

            # Build 8 clean drafts (easy|0 and easy|1 share exact text `dup_txt`)
            draft_fn = _draft_payloads(dup_prob=dup_txt)
            draft_rows = []
            from t092_homework_screen.t092_fill_single84 import _plan_round_drafts
            jobs = _plan_round_drafts(
                [_single_row("s1")], round_idx=1,
                band_by_sid={"s1": {"band": "5-11", "source": "paper_public_16", "lengths": ["short", "long"], "conflict": False}},
                previous_by_sid={"s1": []},
            )
            for jb in jobs:
                seed = 50000 + 10000 + jb["global_draft_idx"] * 31
                draft_rows.append({
                    "draft_key": jb["draft_key"], "round_idx": 1, "version": jb["version"],
                    "version_order": jb["version_order"], "order_idx": jb["order_idx"], "source_id": "s1",
                    "example_band": "5-11", "example_band_source": "paper_public_16",
                    "target_difficulty": jb["target_difficulty"], "route": jb["route"], "length": jb["length"],
                    "chain_id": jb["chain_id"], "slot_idx": jb["slot_idx"],
                    "raw_draft": draft_fn(jb["prompt"], seed=seed), "calls": 1, "tech_failures": 0, "fatal_error": "",
                })
            _wjl(lr1 / "drafts_r1.jsonl", draft_rows)

            # Legacy verified: easy|0 missing raw solve (solver_failed), easy|1 ALREADY verified with dup_txt!
            # All other 10 items already verified with GOOD_HW_SOL.
            ver_rows = [
                {"cand_key": "r1|v1|s1|easy|0", "status": "solver_failed", "homework_solution": "", "solve_calls": 1, "tech_failures": 1},
                {"cand_key": "r1|v1|s1|easy|1", "status": "verified_ready_for_judge", "homework_solution": GOOD_HW_SOL, "solve_calls": 1, "tech_failures": 0},
                {"cand_key": "r1|v1|s1|medium|0", "status": "verify_unverified", "homework_solution": "", "solve_calls": 1, "tech_failures": 0},
            ]
            _wjl(lr1 / "verified_r1.jsonl", ver_rows)

            # Legacy judged for easy|0 (pos_idx=0, base_seed=100): v0 & v1 clean C, v2 tech_failure!
            _wjl(lr1 / "judged_r1.jsonl", [{
                "cand_key": "r1|v1|s1|easy|0", "prefilter_hit": False,
                "vote_tickets": [
                    {"ticket_id": "t0", "v_idx": 0, "attempt": 0, "seed": 100 + 0 * 1009, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
                    {"ticket_id": "t1", "v_idx": 1, "attempt": 0, "seed": 100 + 1 * 1009, "parse_ok": True, "valid": True, "label": "C", "copy_works": False, "failing_step": "s", "reason": "ok", "response_text": 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'},
                    {"ticket_id": "t2", "v_idx": 2, "attempt": 0, "seed": 100 + 2 * 1009, "parse_ok": False, "valid": False, "label": None, "copy_works": None, "failing_step": "", "reason": "tech_failure:TimeoutError", "response_text": ""},
                ],
            }])

            # Read-only audit reports exact legacy_missing_raw_solve == 1 (medium|0) and 2 complete slots!
            aud = audit_prior_run(prior_run_dir=legacy, single_hw_path=sng)
            self.assertEqual(aud["recoverable_drafts"], 8)
            self.assertEqual(aud["solve_stats"]["legacy_missing_raw_solve"], 1)
            self.assertEqual(aud["judge_complete_ticket_slots"], 2)

            # Next batch must solve ONLY 11 missing items (NOT easy|1!), judge easy|0 with ONLY 1 call (v2!),
            # AND replay pos_idx so easy|0 wins verified_ready_for_judge and easy|1 becomes rejected_duplicate!
            judge_seeds_seen = []
            def _judge_rec(p, seed=None):
                judge_seeds_seen.append(seed)
                return 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}'
            solve_cnt = {"n": 0}
            def _solve_rec(p, seed=None):
                solve_cnt["n"] += 1
                return GOOD_HW_SOL

            rdir = root / "v2_from_legacy"
            res = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=rdir, prior_run_dir=legacy, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no_redraw")),
                solve_fn=_solve_rec, judge_fn=_judge_rec,
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(res["rc"], 0)
            self.assertEqual(solve_cnt["n"], 11)  # 12 - 1 recovered (easy|1)
            # Only v2 of easy|0 (seed = 100 + 2*1009 = 2118) called for pos_idx=0!
            self.assertIn(2118, judge_seeds_seen)
            self.assertNotIn(100, judge_seeds_seen)
            self.assertNotIn(1109, judge_seeds_seen)
            vrows = {r["cand_key"]: r for r in [json.loads(l) for l in (rdir / "round_1/verified_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
            self.assertEqual(vrows["r1|v1|s1|easy|0"]["status"], "verified_ready_for_judge")
            self.assertTrue(str(vrows["r1|v1|s1|easy|1"]["status"]).startswith("rejected_"))
            # Check handoff zero exact duplicate text
            r1_new = [json.loads(l) for l in (rdir / "round_1/j002_train_new_paired_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            norms = [normalize_t023_text(h["problem"]) for h in r1_new[0]["homeworks"]]
            self.assertEqual(len(norms), len(set(norms)))

    def test_deadline_gate_even_on_100pct_cache_hit_and_guards_and_contradiction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib(root)
            two = _wjl(root / "two.jsonl", [_two_row("p0")])
            sng = _wjl(root / "sng.jsonl", [_single_row("s1")])
            p0 = root / "p0"
            _write_prior_snap(p0, "s1")

            # 1) Missing confirm_prior_stopped -> SecurityBoundaryError
            with self.assertRaises(SecurityBoundaryError):
                run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "fresh_no_conf", prior_run_dir=p0, confirm_prior_stopped=False,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: "", judge_fn=lambda *a, **k: "",
                )

            # 2) Subpath run_dir inside prior_run_dir -> SecurityBoundaryError
            with self.assertRaises(SecurityBoundaryError):
                run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=p0 / "nested", prior_run_dir=p0, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: "", judge_fn=lambda *a, **k: "",
                )

            # 3) Run clean batch to populate 100% cache, then re-import with ALREADY-PASSED hard_deadline_epoch
            b_clean = root / "b_clean"
            rc0 = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b_clean, prior_run_dir=p0, confirm_prior_stopped=True,
                draft_fn=_draft_payloads(), solve_fn=lambda p, seed=None: GOOD_HW_SOL,
                judge_fn=lambda p, seed=None: 'Ok.\n{"label":"C","failing_step":"s","copy_works":false}',
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
            )
            self.assertEqual(rc0["rc"], 0)
            b_dl = root / "b_deadline_hit"
            rc_dl = run_fill_single84_v2(
                single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                run_dir=b_dl, prior_run_dir=b_clean, confirm_prior_stopped=True,
                draft_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should_stop_on_deadline")),
                solve_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should_stop_on_deadline")),
                judge_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should_stop_on_deadline")),
                verify_fn=lambda s, a: True, require_math_verify=False,
                expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                gen_concurrency=2, judge_concurrency=1, vote_concurrency=1,
                hard_deadline_epoch=time.time() + 100.0, safety_reserve_seconds=900,
            )
            self.assertEqual(rc_dl["rc"], 2)
            self.assertEqual(rc_dl["budget_stop_reason"], "hard_deadline_reserve_reached")
            self.assertFalse(rc_dl["formal_handoff_written"])
            self.assertFalse((b_dl / "round_1/j002_train_new_paired_r1.jsonl").exists())

            # 4) Contradicting seed in imported vote_tickets -> SecurityBoundaryError!
            b_bad = root / "b_bad_seed"
            b_bad_r1 = b_bad / "round_1"
            _write_prior_snap(b_bad, "s1")
            for fn in ("drafts_r1.jsonl", "raw_solves_r1.jsonl", "vote_tickets_r1.jsonl"):
                (b_bad_r1 / fn).parent.mkdir(parents=True, exist_ok=True)
                (b_bad_r1 / fn).write_text((b_clean / "round_1" / fn).read_text(encoding="utf-8"), encoding="utf-8")
            trows = [json.loads(l) for l in (b_bad_r1 / "vote_tickets_r1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            trows[0]["seed"] = 999999
            _wjl(b_bad_r1 / "vote_tickets_r1.jsonl", trows)
            with self.assertRaises(SecurityBoundaryError):
                run_fill_single84_v2(
                    single_hw_path=sng, existing_two_hw_path=two, calib_lock_path=cdir / "calib_lock.json",
                    prompt_file_path=cdir / "calib_prompt_frozen.txt", exclude_sids={"dev_z"},
                    run_dir=root / "b_reject_seed", prior_run_dir=b_bad, confirm_prior_stopped=True,
                    draft_fn=lambda *a, **k: "", solve_fn=lambda *a, **k: "", judge_fn=lambda *a, **k: "",
                    verify_fn=lambda s, a: True, require_math_verify=False,
                    expected_single_count=1, expected_existing_two_count=1, target_total_paired=2, max_rounds=1,
                    gen_concurrency=1, judge_concurrency=1, vote_concurrency=1,
                )

            # 5) CLI --audit-prior-only returns rc=0 without mutating prior dir
            excl = _wjl(root / "excl.jsonl", [{"source_id": "dev_z"}])
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
            p_aud = subprocess.run([
                sys.executable, "-B", "-m", "t092_homework_screen.t092_fill_single84_v2",
                "--single-hw-jsonl", str(sng), "--existing-two-hw-jsonl", str(two),
                "--prior-run-dir", str(b_clean), "--calib-lock", str(cdir / "calib_lock.json"),
                "--exclude-sids", str(excl), "--audit-prior-only",
            ], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p_aud.returncode, 0, msg=p_aud.stdout + p_aud.stderr)
            self.assertIn("PRIOR_AUDIT_OK", p_aud.stdout)
            self.assertIn("recoverable_drafts: 8", p_aud.stdout)
            self.assertIn("recoverable_raw_solves: 12", p_aud.stdout)


if __name__ == "__main__":
    unittest.main()
