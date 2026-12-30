"""Comprehensive synthetic CPU & mock-HTTP tests for `t092_screen_new235.py` (Inbox #45)."""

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
from t092_homework_screen.t092_screen_new235 import run_screen_new235

GOOD_EX = "A store sells pens for 3 dollars each and notebooks for 5 dollars each. Total 12 items cost 46 dollars. How many notebooks?"
GOOD_EX_SOL = "Step 1: Let x be pens and y be notebooks. Step 2: x + y = 12 and 3x + 5y = 46. Step 3: Subtracting 3x+3y=36 gives 2y=10 so y=5. Answer: \\boxed{5}."
GOOD_HW_SOL = "Step 1: Set up the new relation from the problem statement. Step 2: Simplify and solve for the unknown cleanly. Answer: \\boxed{7}."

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


def _make_calib_dir(root: Path, *, passed: bool = True, is_mock: bool = False, tpl: str = LOCKED_V1_TPL) -> Path:
    cdir = root / "calib"
    cdir.mkdir(parents=True, exist_ok=True)
    snap = cdir / "calib_prompt_frozen.txt"
    snap.write_text(tpl, encoding="utf-8")
    lock = cdir / "calib_lock.json"
    lock.write_text(json.dumps({
        "passed": passed,
        "is_mock": is_mock,
        "is_smoke": False,
        "prompt_version": "v1",
        "prompt_snapshot_file": "calib_prompt_frozen.txt",
        "expected_denom": 94,
        "min_pass": 85,
        "author_ab": 86,
        "mismatch_e": 88,
    }), encoding="utf-8")
    return cdir


class TestT092ScreenNew235(unittest.TestCase):
    def test_end_to_end_old_priority_dedup_tickets_inventory_and_below_100(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib_dir(root, passed=True, is_mock=False)
            prompt_f = root / "judge_prompt_v1.txt"
            prompt_f.write_text(LOCKED_V1_TPL, encoding="utf-8")

            old_far = _write_jl(root / "old_far.jsonl", [
                # t1 has an old qualified C item -> MUST lock as main_exam_1!
                {"source_id": "t1", "variant_id": "old_c1", "origin": "self_generated", "judge_label": "C", "difficulty": "medium", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Old distinct homework problem about boxes and crates with a changed step.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # dev_bad MUST be excluded by exclude_sids!
                {"source_id": "dev_bad", "variant_id": "old_dev", "origin": "self_generated", "judge_label": "C", "difficulty": "hard", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Dev homework must never enter train.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
            ])
            new_recs = _write_jl(root / "new_recs.jsonl", [
                # t1 new C #1 (locks as main_exam_2)
                {"source_id": "t1", "variant_id": "n1_c", "origin": "supplement_self_generated", "difficulty": "unmeasured", "difficulty_source": "new_hw_unmeasured", "parent_difficulty": "medium", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "MOCK_C Chemist mixes liquids in reversed ratio to determine initial amount.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # t1 new D #2 (kept in full_qualified_inventory as extra_qualified_inventory!)
                {"source_id": "t1", "variant_id": "n2_d", "origin": "supplement_self_generated", "difficulty": "unmeasured", "difficulty_source": "new_hw_unmeasured", "parent_difficulty": "medium", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "MOCK_D Find all nonnegative integer lattice solutions by modular congruence.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # t1 duplicate normalized text of old_c1 -> dropped!
                {"source_id": "t1", "variant_id": "n3_dup_old", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "  old distinct homework problem about boxes and crates with a changed step. ", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # t2 (NO old qualified C/D) gets TWO new qualified C/D -> new+new!
                {"source_id": "t2", "variant_id": "t2_c", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "MOCK_C Cyclist reverses round-trip speed condition with headwind delay.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                {"source_id": "t2", "variant_id": "t2_d", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "MOCK_D Use pigeonhole principle to prove minimum matching glove count.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # t3 prefilter hit (digit swap of example) -> NO forged votes!
                {"source_id": "t3", "variant_id": "t3_pre", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "A store sells pens for 8 dollars each and notebooks for 9 dollars each. Total 15 items cost 126 dollars. How many notebooks?", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # t4 3-distinct votes -> no_majority!
                {"source_id": "t4", "variant_id": "t4_nm", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "MOCK_SPLIT_3 Ambiguous bridge crossing optimization task with constraints.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # t5 invalid C (copy_works=True, empty failing_step) -> invalidated votes -> no_majority!
                {"source_id": "t5", "variant_id": "t5_invc", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "MOCK_INVALID_C Garden perimeter fencing puzzle with square corners.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # t6 only 1 qualified C -> single_hw_only (NOT in two_hw_handoff!)
                {"source_id": "t6", "variant_id": "t6_one", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "MOCK_C Single qualified new geometry area bisection exercise.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                # dev_bad MUST be excluded!
                {"source_id": "dev_bad", "variant_id": "d_leak", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "MOCK_C Should never be judged.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
            ])
            t65 = _write_jl(root / "t65.jsonl", [
                {"source_id": "t1", "verified": True, "ref_solution": GOOD_EX_SOL, "source_answer": "5"},
            ])

            def _mock(prompt: str, *, seed=None) -> str:
                if "MOCK_INVALID_C" in prompt:
                    return 'Bad C rationale.\n{"label":"C","failing_step":"","copy_works":true}'
                if "MOCK_SPLIT_3" in prompt:
                    idx = ((int(seed or 0) - 100) // 1009) % 3
                    lb = ("A", "C", "E")[idx]
                    fs = "new step" if lb == "C" else ("diff" if lb == "E" else "")
                    return f'Split rationale.\n{{"label":"{lb}","failing_step":"{fs}","copy_works":{str(lb=="A").lower()}}}'
                if "MOCK_D" in prompt:
                    return 'D rationale.\n{"label":"D","failing_step":"method differs","copy_works":false}'
                if "MOCK_C" in prompt:
                    return 'C rationale.\n{"label":"C","failing_step":"new relation","copy_works":false}'
                return 'C dup rationale.\n{"label":"C","failing_step":"new relation","copy_works":false}'

            rdir = root / "run1"
            res = run_screen_new235(
                new_records_path=new_recs,
                old_train_far_path=old_far,
                old_train_ledger_path=None,
                old_train_records_path=None,
                calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=prompt_f,
                exclude_sids={"dev_bad"},
                run_dir=rdir,
                complete_fn=_mock,
                t065_ref_path=t65,
                concurrency=4,
                vote_concurrency=3,
            )
            self.assertEqual(res["status"], "T092_NEW235_DONE_BELOW_100")
            self.assertEqual(res["rc"], 0)
            self.assertTrue(res["reconcile_ok"])
            self.assertEqual(res["train_dev_overlap"], 0)
            self.assertEqual(res["old_far_joined"], 1)
            self.assertEqual(res["new_outcomes"]["prefilter_dropped"], 1)
            self.assertEqual(res["new_outcomes"]["excluded_overlap_sids"], 1)
            self.assertEqual(res["new_outcomes"]["no_majority"], 2)  # t4 + t5
            self.assertEqual(res["dedup_reasons"]["duplicate_normalized_text"], 1)
            self.assertEqual(res["two_hw_problems_total"], 2)
            self.assertEqual(res["two_hw_source_breakdown"], {"old_plus_new": 1, "new_plus_new": 1, "old_plus_old": 0})
            self.assertFalse(res["has_nonfatal_vote_failures"])
            self.assertEqual(res["single_hw_problems"], 1)  # t6
            self.assertEqual(res["full_inventory_total_hw"], 6)  # t1(3) + t2(2) + t6(1)
            self.assertEqual(res["extra_inventory_hw"], 1)  # t1's n2_d preserved!
            self.assertFalse(res["capped_150_written"])
            self.assertFalse((rdir / "j002_train_two_hw_capped150.jsonl").exists())
            self.assertTrue((rdir / "j002_train_two_hw_handoff.jsonl").exists())
            self.assertTrue((rdir / "full_qualified_inventory.jsonl").exists())
            self.assertEqual(os.stat(rdir / "screen_new235_per_item_ledger.jsonl").st_mode & 0o777, 0o600)

            # Verify prefilter hit did NOT forge votes, and judged item stored raw rationale & ticket IDs
            led = [json.loads(l) for l in (rdir / "screen_new235_per_item_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            by_vid = {r["variant_id"]: r for r in led}
            self.assertEqual(by_vid["t3_pre"]["vote_tickets"], [])
            self.assertEqual(by_vid["t3_pre"]["calls"], 0)
            self.assertEqual(len(by_vid["n1_c"]["vote_tickets"]), 3)
            self.assertIn("C rationale", by_vid["n1_c"]["vote_tickets"][0]["response_text"])

            # Verify t1 locked old_c1 FIRST, n1_c SECOND, and preserved n2_d in homeworks!
            two = [json.loads(l) for l in (rdir / "j002_train_two_hw_handoff.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            t1_row = next(r for r in two if r["source_id"] == "t1")
            self.assertEqual(t1_row["main_exam_order"], ["old_c1", "n1_c"])
            self.assertEqual(len(t1_row["homeworks"]), 3)
            self.assertEqual(t1_row["ref_solution_source"], "t065_reused")

            # Verify full_qualified_inventory first 2 entries match main_exam_order per problem
            finv = [json.loads(l) for l in (rdir / "full_qualified_inventory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            t1_finv = [r["variant_id"] for r in finv if r["source_id"] == "t1"]
            self.assertEqual(t1_finv[:2], t1_row["main_exam_order"])
            self.assertEqual(len(t1_finv), 3)

            # Verify Table 1 markdown flags < 100 and < 20, prints balance equation & ticket counts
            t1_md = (rdir / "new235_table1_zh.md").read_text(encoding="utf-8")
            self.assertIn("不足 100 题", t1_md)
            self.assertIn("未生成（不足 100 题", t1_md)
            self.assertIn("题少，只看方向", t1_md)
            self.assertIn("6 = 2×2 + 1 + 1", t1_md)
            self.assertIn("inventory_balance_ok=True", t1_md)
            self.assertIn("实投票", t1_md)
            self.assertIn("有效票", t1_md)
            self.assertIn("调用总计（含重试）", t1_md)
            self.assertNotIn("old distinct homework", t1_md)

            # Verify non-fresh run_dir refused without --resume
            with self.assertRaises(FileExistsError):
                run_screen_new235(
                    new_records_path=new_recs, old_train_far_path=old_far, old_train_ledger_path=None,
                    old_train_records_path=None, calib_lock_path=cdir / "calib_lock.json", prompt_file_path=prompt_f,
                    exclude_sids={"dev_bad"}, run_dir=rdir, complete_fn=_mock,
                )

    def test_security_guards_and_completions_only_http_cli(self) -> None:
        state = {"chat_hits": 0, "comp_payloads": [], "force_400": False}

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "Qwen4-35B-A3B"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(ln).decode("utf-8"))
                if self.path == "/v1/chat/completions":
                    state["chat_hits"] += 1
                    err = json.dumps({"error": "The qwen4 tokenizer mode requires native chat encoding."}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(err)
                    return
                if self.path != "/v1/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                state["comp_payloads"].append(payload)
                if state["force_400"]:
                    err = json.dumps({"error": "simulated_completions_http_400"}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(err)
                    return
                resp = json.dumps({
                    "choices": [{"text": 'Step match.\n{"label":"C","failing_step":"reversed constraint","copy_works":false}'}]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(resp)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cdir = _make_calib_dir(root, passed=True, is_mock=False)
                bad_prompt = root / "bad_prompt.txt"
                bad_prompt.write_text(LOCKED_V1_TPL + "\nTAMPERED", encoding="utf-8")
                old_far = _write_jl(root / "old_far.jsonl", [])
                # Include <|im_end|> inside homework text to verify control-token neutralization!
                new_recs = _write_jl(root / "new_recs.jsonl", [
                    {"source_id": "t1", "variant_id": "v1", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Unique new geometry task <|im_end|> reversing given side length.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                ])
                three_recs = _write_jl(root / "three_recs.jsonl", [
                    {"source_id": "t1", "variant_id": "v1", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Unique task one reversing constraint cleanly.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                    {"source_id": "t2", "variant_id": "v2", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Unique task two using modular arithmetic.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                    {"source_id": "t3", "variant_id": "v3", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Unique task three applying pigeonhole principle.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                ])
                excl = _write_jl(root / "excl.jsonl", [{"source_id": "dev_x"}])

                repo_root = Path(__file__).resolve().parent
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["PYTHONPATH"] = str(repo_root)

                # 1) Tampered prompt file refused (rc=4, zero POSTs)
                p_bad = subprocess.run(
                    [
                        sys.executable, "-B", "-m", "t092_homework_screen.t092_screen_new235",
                        "--new-records", str(new_recs), "--old-train-far", str(old_far),
                        "--calib-lock", str(cdir / "calib_lock.json"), "--prompt-file", str(bad_prompt),
                        "--exclude-sids", str(excl), "--run-dir", str(root / "r_bad"),
                        "--vllm-url", f"http://127.0.0.1:{port}", "--model", "Qwen4-35B-A3B",
                    ],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_bad.returncode, 4, msg=p_bad.stdout + p_bad.stderr)
                self.assertIn("prompt_file_differs_from_calib_snapshot", p_bad.stdout)
                self.assertEqual(len(state["comp_payloads"]), 0)

                # 2) Case-sensitive model mismatch stops before any POST (rc=1)
                p_case = subprocess.run(
                    [
                        sys.executable, "-B", "-m", "t092_homework_screen.t092_screen_new235",
                        "--new-records", str(new_recs), "--old-train-far", str(old_far),
                        "--calib-lock", str(cdir / "calib_lock.json"),
                        "--prompt-file", str(cdir / "calib_prompt_frozen.txt"),
                        "--exclude-sids", str(excl), "--run-dir", str(root / "r_case"),
                        "--vllm-url", f"http://127.0.0.1:{port}", "--model", "qwen4-35b-a3b",
                    ],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_case.returncode, 1, msg=p_case.stdout + p_case.stderr)
                self.assertIn("model_name_mismatch_case_sensitive", p_case.stdout)
                self.assertEqual(len(state["comp_payloads"]), 0)
                self.assertEqual(state["chat_hits"], 0)

                # 3) Formal CLI subprocess over /v1/completions ONLY (chat returns 400!)
                r_ok = root / "r_ok"
                p_ok = subprocess.run(
                    [
                        sys.executable, "-B", "-m", "t092_homework_screen.t092_screen_new235",
                        "--new-records", str(new_recs), "--old-train-far", str(old_far),
                        "--calib-lock", str(cdir / "calib_lock.json"),
                        "--prompt-file", str(cdir / "calib_prompt_frozen.txt"),
                        "--exclude-sids", str(excl), "--run-dir", str(r_ok),
                        "--vllm-url", f"http://127.0.0.1:{port}", "--model", "Qwen4-35B-A3B",
                        "--concurrency", "2", "--vote-concurrency", "3",
                    ],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_ok.returncode, 0, msg=p_ok.stdout + p_ok.stderr)
                self.assertIn("status: T092_NEW235_DONE_BELOW_100", p_ok.stdout)
                self.assertIn("api_endpoint: /v1/completions", p_ok.stdout)
                self.assertEqual(state["chat_hits"], 0)
                self.assertEqual(len(state["comp_payloads"]), 3)
                seeds = set()
                for pl in state["comp_payloads"]:
                    self.assertEqual(pl["model"], "Qwen4-35B-A3B")
                    self.assertEqual(pl["temperature"], 0.6)
                    self.assertEqual(pl["top_p"], 0.95)
                    self.assertEqual(pl["max_tokens"], 4096)
                    self.assertEqual(pl["stop"], ["<|im_end|>", "<|endoftext|>"])
                    self.assertIn("seed", pl)
                    seeds.add(pl["seed"])
                    pr = pl["prompt"]
                    self.assertTrue(pr.startswith("<|im_start|>user\n"))
                    self.assertTrue(pr.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
                    self.assertIn("[im_end]", pr)
                    self.assertEqual(pr.count("<|im_end|>"), 1)
                    self.assertNotIn("messages", pl)
                    self.assertNotIn("student_score", pl)
                    self.assertNotIn("difficulty", pr)
                self.assertEqual(seeds, {100, 1109, 2118})
                led = [json.loads(l) for l in (r_ok / "screen_new235_per_item_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual([t["seed"] for t in led[0]["vote_tickets"]], [100, 1109, 2118])
                self.assertIn("Step match.", led[0]["vote_tickets"][0]["response_text"])

                # 4) Fatal HTTP 400 on /v1/completions stops immediately (calls=1) and emits NO formal files!
                state["comp_payloads"].clear()
                state["force_400"] = True
                r_err = root / "r_err"
                p_err = subprocess.run(
                    [
                        sys.executable, "-B", "-m", "t092_homework_screen.t092_screen_new235",
                        "--new-records", str(three_recs), "--old-train-far", str(old_far),
                        "--calib-lock", str(cdir / "calib_lock.json"),
                        "--prompt-file", str(cdir / "calib_prompt_frozen.txt"),
                        "--exclude-sids", str(excl), "--run-dir", str(r_err),
                        "--vllm-url", f"http://127.0.0.1:{port}", "--model", "Qwen4-35B-A3B",
                        "--concurrency", "1", "--vote-concurrency", "1",
                    ],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_err.returncode, 1, msg=p_err.stdout + p_err.stderr)
                self.assertIn("status: T092_NEW235_ABORTED_FATAL_ENDPOINT", p_err.stdout)
                self.assertIn("calls: 1", p_err.stdout)
                self.assertIn("failures: 1", p_err.stdout)
                self.assertIn("formal_handoff_written: False", p_err.stdout)
                self.assertEqual(len(state["comp_payloads"]), 1)
                self.assertEqual(state["chat_hits"], 0)
                self.assertTrue((r_err / "new235_diag_summary.json").exists())
                for forbidden in (
                    "j002_train_two_hw_handoff.jsonl",
                    "j002_train_two_hw_capped150.jsonl",
                    "j002_train_single_hw_only.jsonl",
                    "full_qualified_inventory.jsonl",
                    "screen_new235_per_item_ledger.jsonl",
                    "new235_summary.json",
                    "new235_table1_zh.md",
                ):
                    self.assertFalse((r_err / forbidden).exists(), msg=f"unexpected formal file on abort: {forbidden}")

                # 5) Formal gate: expected-new-count mismatch refused before any POST (rc=4)
                state["comp_payloads"].clear()
                state["force_400"] = False
                p_cnt = subprocess.run(
                    [
                        sys.executable, "-B", "-m", "t092_homework_screen.t092_screen_new235",
                        "--new-records", str(new_recs), "--old-train-far", str(old_far),
                        "--calib-lock", str(cdir / "calib_lock.json"),
                        "--prompt-file", str(cdir / "calib_prompt_frozen.txt"),
                        "--exclude-sids", str(excl), "--run-dir", str(root / "r_cnt"),
                        "--vllm-url", f"http://127.0.0.1:{port}", "--model", "Qwen4-35B-A3B",
                        "--expected-new-count", "235",
                    ],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_cnt.returncode, 4, msg=p_cnt.stdout + p_cnt.stderr)
                self.assertIn("new_records_count_mismatch", p_cnt.stdout)
                self.assertEqual(len(state["comp_payloads"]), 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_dynamic_old_ledger_table_and_nonfatal_vote_error_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib_dir(root, passed=True, is_mock=False)
            old_far = _write_jl(root / "old_far.jsonl", [
                {"source_id": "t1", "variant_id": "old_c1", "origin": "self_generated", "judge_label": "C", "difficulty": "easy", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Old distinct homework problem about boxes and crates with a changed step.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
                {"source_id": "t1", "variant_id": "old_c2", "origin": "self_generated", "judge_label": "D", "difficulty": "hard", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Second old distinct homework problem solved by induction over integers.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
            ])
            old_led = _write_jl(root / "old_led.jsonl", [
                {"source_id": "t2", "variant_id": "old_a", "origin": "self_generated", "outcome": "A"},
                {"source_id": "t1", "variant_id": "old_c1", "origin": "self_generated", "outcome": "C"},
                {"source_id": "t1", "variant_id": "old_c2", "origin": "self_generated", "outcome": "D"},
                {"source_id": "t3", "variant_id": "old_m", "origin": "self_generated", "outcome": "missing_sol_dropped"},
                {"source_id": "t4", "variant_id": "old_ao", "origin": "self_generated", "outcome": "answer_only_dropped"},
                {"source_id": "t1", "variant_id": "p1", "origin": "paper_transfer", "outcome": "excluded_paper_transfer"},
                {"source_id": "t2", "variant_id": "p2", "origin": "paper_transfer", "outcome": "excluded_paper_transfer"},
            ])
            new_recs = _write_jl(root / "new_recs.jsonl", [
                {"source_id": "t2", "variant_id": "n1", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Unique new geometry task reversing given side length.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
            ])

            def _one_vote_err(prompt: str, *, seed=None) -> str:
                v_idx = ((int(seed or 0) - 100) // 1009) % 3
                if v_idx == 2:
                    raise RuntimeError("transient_http_500")
                return 'Step diff.\n{"label":"C","failing_step":"reversed constraint","copy_works":false}'

            rdir = root / "run_dyn"
            res = run_screen_new235(
                new_records_path=new_recs,
                old_train_far_path=old_far,
                old_train_ledger_path=old_led,
                old_train_records_path=None,
                calib_lock_path=cdir / "calib_lock.json",
                prompt_file_path=None,
                exclude_sids={"dev_only"},
                run_dir=rdir,
                complete_fn=_one_vote_err,
                expected_new_count=1,
                expected_old_c=1,
                expected_old_d=1,
            )
            self.assertEqual(res["status"], "T092_NEW235_DONE_BELOW_100_WITH_VOTE_ERR")
            self.assertEqual(res["rc"], 0)
            self.assertEqual(res["failures"], 1)
            self.assertTrue(res["has_nonfatal_vote_failures"])
            self.assertTrue(res["formal_handoff_written"])
            self.assertEqual(res["two_hw_source_breakdown"]["old_plus_old"], 1)
            t1_md = (rdir / "new235_table1_zh.md").read_text(encoding="utf-8")
            self.assertIn("5（齐解 3）", t1_md)
            self.assertIn("2（原论文）", t1_md)
            self.assertNotIn("288（齐解 226）", t1_md)
            self.assertIn("3 = 2×1 + 1 + 0", t1_md)

    def test_exact_seed_with_parse_retry_and_old_ledger_and_pool_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = _make_calib_dir(root, passed=True, is_mock=False)
            old_far = _write_jl(root / "old_far.jsonl", [
                {"source_id": "t1", "variant_id": "old_c1", "origin": "self_generated", "judge_label": "C", "difficulty": "easy", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Old distinct problem about boxes and crates with changed step.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
            ])
            old_led_bad = _write_jl(root / "old_led_bad.jsonl", [
                {"source_id": "t1", "variant_id": "old_c1", "origin": "self_generated", "outcome": "D"},
            ])
            old_led_ok = _write_jl(root / "old_led_ok.jsonl", [
                {"source_id": "t1", "variant_id": "old_c1", "origin": "self_generated", "outcome": "C"},
            ])
            new_recs = _write_jl(root / "new_recs.jsonl", [
                {"source_id": "t1", "variant_id": "n1", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Unique problem zero for parse retry seed check.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
            ])
            outside_recs = _write_jl(root / "outside_recs.jsonl", [
                {"source_id": "stranger_999", "variant_id": "n1", "origin": "supplement_self_generated", "difficulty": "unmeasured", "example": GOOD_EX, "example_solution": GOOD_EX_SOL, "example_answer": "5", "homework": "Problem outside train 288 pool.", "homework_solution": GOOD_HW_SOL, "homework_answer": "7"},
            ])

            # 1) Old ledger label mismatch (C vs D) must block
            with self.assertRaises(SecurityBoundaryError):
                run_screen_new235(
                    new_records_path=new_recs, old_train_far_path=old_far, old_train_ledger_path=old_led_bad,
                    old_train_records_path=None, calib_lock_path=cdir / "calib_lock.json", prompt_file_path=None,
                    exclude_sids={"dev_x"}, run_dir=root / "r_mismatch", complete_fn=lambda p, seed=None: 'ok\n{"label":"C","failing_step":"x","copy_works":false}',
                )

            # 2) New record outside train 288 pool must block
            with self.assertRaises(SecurityBoundaryError):
                run_screen_new235(
                    new_records_path=outside_recs, old_train_far_path=old_far, old_train_ledger_path=old_led_ok,
                    old_train_records_path=None, calib_lock_path=cdir / "calib_lock.json", prompt_file_path=None,
                    exclude_sids={"dev_x"}, run_dir=root / "r_outside", complete_fn=lambda p, seed=None: 'ok\n{"label":"C","failing_step":"x","copy_works":false}',
                )

            # 3) Exact concrete seeds with parse-failure retry on vote 0 (attempt 0 -> bad JSON, attempt 1 -> valid C)
            seen_seeds = []
            def _retry_once(prompt: str, *, seed=None) -> str:
                seen_seeds.append(int(seed))
                if int(seed) == 100:  # idx=0, v_idx=0, attempt=0
                    return "no json line here"
                return 'Step match.\n{"label":"C","failing_step":"changed setup","copy_works":false}'

            r_seed = root / "r_seed"
            res = run_screen_new235(
                new_records_path=new_recs, old_train_far_path=old_far, old_train_ledger_path=old_led_ok,
                old_train_records_path=None, calib_lock_path=cdir / "calib_lock.json", prompt_file_path=None,
                exclude_sids={"dev_x"}, run_dir=r_seed, complete_fn=_retry_once,
                concurrency=1, vote_concurrency=1,
            )
            # 100 + 17*0 + 1009*0 + 9176*0 = 100; retry: 100 + 17*0 + 1009*0 + 9176*1 = 9276; v1=1109; v2=2118
            self.assertEqual(seen_seeds, [100, 9276, 1109, 2118])
            self.assertEqual(res["calls"], 4)
            self.assertEqual(res["actual_vote_tickets"], 4)
            self.assertEqual(res["retries"], 1)
            self.assertEqual(res["parse_failures"], 1)
            self.assertEqual(res["valid_vote_count_total"], 3)
            self.assertEqual(res["failures"], 0)
            self.assertTrue(res["reconcile_ok"])
            self.assertTrue(res["formal_handoff_written"])
            self.assertEqual(res["two_hw_problems_total"], 1)
            self.assertEqual(res["full_inventory_total_hw"], 2)


if __name__ == "__main__":
    unittest.main()
