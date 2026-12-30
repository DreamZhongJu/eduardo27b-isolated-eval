"""Comprehensive synthetic integration tests for J-002 Step 2-3 handoff (item 16 all 3 risks)."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from step4_lora.j001_join import join_j001_to_j002
from t093_error_explanation.isolation import IsolationViolationError

REPO_ROOT = Path(__file__).resolve().parent.parent
SH = REPO_ROOT / "step2_3_launch" / "launch_step2_3_handoff.sh"
CHK = REPO_ROOT / "step2_3_launch" / "check_step2_3_outcome.py"
PY = sys.executable


def _row(sid: str, split: str, *, n_hw: int = 2, st: str = "self_built", ref_ok: bool = False, ref_src: str = "missing", extra_hw: dict | None = None) -> dict:
    hws = []
    for i in range(n_hw):
        h = {"homework_id": f"{sid}_h{i}", "problem": f"hw {sid} {i}", "answer": str(i + 1), "grade_label": "C" if i == 0 else "D", "source_type": st, "difficulty": "medium"}
        if extra_hw:
            h.update(extra_hw)
        hws.append(h)
    return {
        "source_id": sid, "split": split, "source_problem": f"ex {sid}", "source_answer": "42",
        "ref_solution": "Step 1: solve." if ref_ok else None, "ref_solution_verified": ref_ok, "ref_solution_source": ref_src,
        "homeworks": hws,
    }


def _w(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestLaunchHandoffItem16(unittest.TestCase):
    def test_end_to_end_j001_join_preflight_launch_shared_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            # J-001 -> J-002 provenance integration (train & dev!)
            j001_tr = [{"split": "train", "source_id": "t1", "qualified": [{"variant_id": "v1", "label": "C"}, {"variant_id": "v2", "label": "D"}, {"variant_id": "v_unv", "label": "C"}, {"variant_id": "v_pt", "label": "D"}]}]
            pool_tr = {"t1": {"source_problem": "e1", "source_answer": "42", "variants": [
                {"variant_id": "v1", "problem": "h1", "answer": "1", "source_type": "self_built"},
                {"variant_id": "v2", "problem": "h2", "answer": "2", "source_type": "self_generated", "origin": "self_generated", "origin_verified": True},
                {"variant_id": "v_unv", "problem": "h3", "answer": "3", "source_type": "self_generated"},
                {"variant_id": "v_pt", "problem": "h4", "answer": "4", "source_type": "paper_transfer"},
            ]}}
            tr_rows, st = join_j001_to_j002(j001_manifest_rows=j001_tr, pool_by_source_id=pool_tr, ref_solutions_by_source_id={}, expected_split="train", other_split_source_ids=["d1"])
            self.assertEqual(len(tr_rows), 1)
            self.assertEqual(st["mapped_self_generated_verified"], 1)
            self.assertEqual(st["rejected_unverified_self_generated"], 1)
            self.assertEqual(st["rejected_non_self_built"], 1)
            tr = td / "train.jsonl"
            dv = td / "dev.jsonl"
            _w(tr, tr_rows)
            _w(dv, [_row("d1", "dev", n_hw=1)])

            env = dict(os.environ, PY_BIN=PY)
            dl = int(time.time()) + 10000
            r = subprocess.run(["bash", str(SH), "--dry-run", "--mode", "smoke", "--manifest", str(tr), "--dev-manifest", str(dv), "--run-dir", "/dev/shm/zhujie_a_group/j002_i16_dry", "--deadline-epoch", str(dl)], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            self.assertIn(f"deadline_epoch: {dl}", r.stdout)
            self.assertIn("fast_ld_library_prefix:", r.stdout)
            self.assertIn("qwen4_ld_library_prefix:", r.stdout)

            # mode=full WITHOUT shared deadline_epoch MUST FAIL
            tm_no_dl = td / "timing_no_dl.json"
            tm_no_dl.write_text(json.dumps({"smoke_problems": 1, "ref_seconds": 1, "example_seconds": 1, "teacher_seconds": 1, "hw_eval_seconds": 1}), encoding="utf-8")
            r_nodl = subprocess.run(["bash", str(SH), "--dry-run", "--mode", "full", "--smoke-timing-json", str(tm_no_dl), "--manifest", str(tr), "--dev-manifest", str(dv), "--run-dir", "/dev/shm/zhujie_a_group/j002_i16_dry"], capture_output=True, text=True, env=env)
            self.assertNotEqual(r_nodl.returncode, 0)
            self.assertIn("MISSING_SHARED_DEADLINE_EPOCH", r_nodl.stderr)

            # mode=full WITH shared deadline_epoch in timing.json checks remaining budget against 100 problems
            tm_dl = td / "timing_dl.json"
            tm_dl.write_text(json.dumps({"smoke_problems": 1, "ref_seconds": 1, "example_seconds": 1, "teacher_seconds": 1, "hw_eval_seconds": 1, "deadline_epoch": dl}), encoding="utf-8")
            r_bud = subprocess.run(["bash", str(SH), "--dry-run", "--mode", "full", "--smoke-timing-json", str(tm_dl), "--manifest", str(tr), "--dev-manifest", str(dv), "--run-dir", "/dev/shm/zhujie_a_group/j002_i16_dry"], capture_output=True, text=True, env=env)
            # Only 1 train problem -> INSUFFICIENT_PROBLEMS_BELOW_100 -> non-zero
            self.assertNotEqual(r_bud.returncode, 0)
            self.assertIn("INSUFFICIENT_PROBLEMS_BELOW_100", r_bud.stdout)
            # Explicit --deadline-epoch attempting to EXTEND recorded smoke deadline MUST FAIL!
            r_ext = subprocess.run(["bash", str(SH), "--dry-run", "--mode", "full", "--smoke-timing-json", str(tm_dl), "--deadline-epoch", str(dl + 600), "--manifest", str(tr), "--dev-manifest", str(dv), "--run-dir", "/dev/shm/zhujie_a_group/j002_i16_dry"], capture_output=True, text=True, env=env)
            self.assertNotEqual(r_ext.returncode, 0)
            self.assertIn("CANNOT_EXTEND_SHARED_DEADLINE_EPOCH", r_ext.stderr)

            # Dev unverified provenance MUST also be rejected
            dv_bad = td / "dev_bad.jsonl"
            _w(dv_bad, [_row("d1", "dev", n_hw=1, st="paper_transfer")])
            r_db = subprocess.run(["bash", str(SH), "--dry-run", "--mode", "smoke", "--manifest", str(tr), "--dev-manifest", str(dv_bad), "--run-dir", "/dev/shm/zhujie_a_group/j002_i16_dry"], capture_output=True, text=True, env=env)
            self.assertNotEqual(r_db.returncode, 0)

            # Deleted token t035_ckpt MUST be rejected
            r_t035 = subprocess.run(["bash", str(SH), "--dry-run", "--mode", "smoke", "--manifest", str(tr), "--dev-manifest", str(dv), "--run-dir", "/dev/shm/zhujie_a_group/j002_i16_dry"], capture_output=True, text=True, env=dict(env, MODEL_QWEN36="/dev/shm/zhujie_a_group/t035_ckpt/foo"))
            self.assertNotEqual(r_t035.returncode, 0)

            # Deadline > 10800s from now rejected
            r_over = subprocess.run(["bash", str(SH), "--dry-run", "--mode", "smoke", "--manifest", str(tr), "--dev-manifest", str(dv), "--run-dir", "/dev/shm/zhujie_a_group/j002_i16_dry", "--deadline-epoch", str(int(time.time()) + 20000)], capture_output=True, text=True, env=env)
            self.assertNotEqual(r_over.returncode, 0)

    def test_ref_failed_4x_outcome_check_and_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            cli_dir = td / "cli_out"
            cli_dir.mkdir()
            (cli_dir / "summary.json").write_text(json.dumps({"problems_ref_failed_4x": 1, "proceed_to_step4": True}), encoding="utf-8")
            (cli_dir / "ref_solutions.jsonl").write_text(json.dumps({"source_id": "t_fail", "verified": False, "source": "failed_4x"}) + "\n", encoding="utf-8")
            (cli_dir / "timing.json").write_text(json.dumps({"smoke_problems": 2, "ref_seconds": 1, "example_seconds": 1, "teacher_seconds": 1, "hw_eval_seconds": 1}), encoding="utf-8")
            tr = td / "train.jsonl"
            dv = td / "dev.jsonl"
            rs = td / "reserve.jsonl"
            _w(tr, [_row("t_ok", "train"), _row("t_fail", "train")])
            _w(dv, [_row("d1", "dev", n_hw=1)])
            _w(rs, [_row("d1", "train"), _row("t_rep", "train")])  # wait d1 must not be in reserve; test disjointness below
            _w(rs, [_row("t_rep", "train", st="self_generated", extra_hw={"origin": "self_generated", "origin_verified": True})])
            out = td / "oc"
            dl = int(time.time()) + 9000
            r = subprocess.run([PY, "-B", str(CHK), "--cli-run-dir", str(cli_dir), "--manifest", str(tr), "--dev-manifest", str(dv), "--out-dir", str(out), "--reserve-manifest", str(rs), "--deadline-epoch", str(dl)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 5, msg=r.stderr)
            self.assertIn("STOP_REF_FAILED_4X_NEEDS_REPLACEMENT", r.stdout)
            self.assertIn("effect_valid: False", r.stdout)
            self.assertIn("replacement_selected_count: 1", r.stdout)
            repl_p = out / "train_replacement_manifest.jsonl"
            self.assertEqual(stat.S_IMODE(repl_p.stat().st_mode), 0o600)
            sids = [json.loads(x)["source_id"] for x in repl_p.read_text().splitlines() if x.strip()]
            self.assertEqual(sids, ["t_ok", "t_rep"])
            oc_j = json.loads((out / "outcome_check.json").read_text())
            self.assertTrue(oc_j["verified_in_first_n"])
            self.assertEqual(oc_j["replaced_positions"], [1])
            self.assertFalse(oc_j["formal_admission_ok"])
            # deadline_epoch stamped into timing.json
            tm_after = json.loads((cli_dir / "timing.json").read_text())
            self.assertEqual(tm_after["deadline_epoch"], dl)


if __name__ == "__main__":
    unittest.main()
