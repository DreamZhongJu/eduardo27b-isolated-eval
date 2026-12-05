"""Unit tests for T-046 Qwen4 datagen (Stage 0 #6 all 5 required checks + pipeline tools)."""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from stream_train import __main__ as cli
from stream_train import pipeline as p

from tools.qwen4_datagen.calibrate_grader import run_calibration
from tools.qwen4_datagen.cpu_recheck_calibration import run_cpu_recheck
from tools.qwen4_datagen.cpu_recheck_trial_rewrites import audit_trial_rewrites
from tools.qwen4_datagen.qwen4_model_setup import compute_local_sha256_manifest
from tools.qwen4_datagen.dedup import is_pair_overlap
from tools.qwen4_datagen.gap_and_inputs import run_gap_analysis
from tools.qwen4_datagen.merge_and_dedup import merge_and_dedup_exports
from tools.qwen4_datagen.runner import run_queues
from tools.qwen4_datagen.serving_proxy import parse_args as proxy_parse_args
from tools.qwen4_datagen.spotcheck_27b import run_spotcheck

EXPECTED_SKILL_SHA256 = "fb632995bb456165685fa9d0c6b1dbe4c3519fa7c3b2f7080c5b512d27cd40b4"


class Qwen4DatagenTest(unittest.TestCase):
    def setUp(self) -> None:
        ram = Path('/dev/shm')
        td = str(ram) if ram.is_dir() and os.access(ram, os.W_OK) else None
        self.tmp = tempfile.TemporaryDirectory(dir=td)
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_1_config_accepts_only_local_endpoints(self) -> None:
        cfg_path = self.root / "cfg.json"
        base_cfg = {
            "namespace": "ns-test",
            "api_base": "http://127.0.0.1:9001/v1",
            "api_model": "qwen4-35b-a3b",
            "student_base": "http://localhost:9002/v1",
            "student_model": "student-8b",
        }
        for local_url in ("http://127.0.0.1:9001/v1", "http://localhost:9001/v1", "http://[::1]:9001/v1"):
            c = dict(base_cfg, api_base=local_url)
            cfg_path.write_text(json.dumps(c), encoding="utf-8")
            parsed = cli.config(cfg_path)
            self.assertEqual(parsed["api_workers"], 32)
            self.assertEqual(parsed["samples_per_candidate"], 16)

        for bad_url in (
            "https://api.agnes-ai.cn/v1",
            "https://example.com/v1",
            "http://10.0.0.5:8000/v1",
            "http://user:pass@127.0.0.1:8000/v1",
        ):
            c = dict(base_cfg, api_base=bad_url)
            cfg_path.write_text(json.dumps(c), encoding="utf-8")
            with self.assertRaises(ValueError, msg=f"Should reject {bad_url}"):
                cli.config(cfg_path)

    def test_2_window_32_cooldown_02_to_5_and_idle_sleep_05(self) -> None:
        win = cli.AdaptiveAPIWindow()
        self.assertEqual(win.maximum, 32)
        self.assertEqual(win.limit, 1)
        self.assertEqual(win.cooldown_base, 0.2)
        self.assertEqual(win.cooldown_cap, 5.0)

        for expected in range(2, 33):
            lease = win.acquire()
            win.report(lease, "success")
            win.release()
            self.assertEqual(win.limit, expected)
            self.assertEqual(win.max_limit, expected)

        l1 = win.acquire()
        with patch("time.monotonic", return_value=100.0):
            win.report(l1, "congestion")
        win.release()
        self.assertEqual(win.limit, 16)
        self.assertAlmostEqual(win.blocked_until, 100.2, places=6)

        for _ in range(10):
            win.blocked_until = 0.0
            l2 = win.acquire()
            with patch("time.monotonic", return_value=200.0):
                win.report(l2, "congestion")
            win.release()
        self.assertAlmostEqual(win.blocked_until, 205.0, places=6)

        loop_src = inspect.getsource(cli.loop)
        self.assertIn("time.sleep(0.5)", loop_src)
        self.assertNotIn("time.sleep(2)", loop_src)

    def test_3_protocol_skill_params_timeouts_unchanged_and_thinking_toggle(self) -> None:
        self.assertEqual(hashlib.sha256(p.SKILL.encode()).hexdigest(), EXPECTED_SKILL_SHA256)
        self.assertEqual(p.PARAMS["temperature"], 0.6)
        self.assertEqual(p.PARAMS["top_p"], 0.9)
        self.assertEqual(p.PARAMS["top_k"], 50)
        self.assertEqual(p.PARAMS["max_tokens"], 4096)
        self.assertEqual(inspect.signature(p.request_json).parameters["timeout"].default, 900)
        self.assertIn("timeout=1800", inspect.getsource(p.student))
        self.assertEqual(p.next_proposal({"source_id": "s1"}, 6, []), [])
        self.assertEqual(len(p.next_proposal({"source_id": "s1"}, 5, [])), 1)

        seen_bodies = []

        def fake_req(url, body, key, *, timeout=900):
            seen_bodies.append(body)
            return {
                "model": body["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": "{\"ok\": true}"}}],
                "usage": {"total_tokens": 10},
            }, [200]

        with patch.object(p, "request_json", side_effect=fake_req):
            p.api_message("http://127.0.0.1:9000/v1", "k", "qwen4-35b-a3b", "hi", thinking=True)
            p.api_message("http://127.0.0.1:9000/v1", "test-api-key", "qwen4-35b-a3b", "hi", thinking=False)
        self.assertEqual(seen_bodies[0]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(seen_bodies[1]["chat_template_kwargs"], {"enable_thinking": False})

    def _make_synthetic_corpus(self, *, inject_val_overlap: bool = False):
        s_dir = self.root / "synth"
        s_dir.mkdir(parents=True, exist_ok=True)
        train_rows = []
        t031_rows = []
        t023_rows = []

        for idx in range(4):
            sid = f"src-{idx}"
            prob = f"SENTINEL_PROB_{idx}: Solve x + {idx + 1} = 10 over real numbers with unique alpha_{idx}."
            ans = f"SENTINEL_ANS_{idx}"
            train_rows.append({"source_id": sid, "source_row_index": idx, "problem": prob, "answer": ans})
            t031_rows.append({"source_id": sid, "n_correct_hybrid": 8, "n_scored": 16})
            if idx == 0:
                vars_list = []
            elif idx == 1:
                vars_list = [{"variant_id": "v1", "problem": "existing easy var 1", "n_correct_hybrid": 14, "n_scored": 16}]
            else:
                vars_list = [
                    {"variant_id": "ve", "problem": "existing easy var 2", "n_correct_hybrid": 14, "n_scored": 16},
                    {"variant_id": "vm", "problem": "existing mid var 2", "n_correct_hybrid": 8, "n_scored": 16},
                    {"variant_id": "vh", "problem": "existing hard var 2", "n_correct_hybrid": 1, "n_scored": 16},
                ]
            t023_rows.append({
                "source_id": sid,
                "split": "train",
                "source_problem": prob,
                "source_answer": ans,
                "variants": vars_list,
            })

        val_sid = "src-0" if inject_val_overlap else "val-0"
        val_prob = "SENTINEL_PROB_VAL: Compute 3^4 + 2^5 in modular arithmetic."
        val_rows = [{"source_id": val_sid, "problem": val_prob, "answer": "113", "variants": [{"problem": "val variant 0 alpha"}]}]

        train_p = s_dir / "train.jsonl"
        val_p = s_dir / "val.jsonl"
        t031_p = s_dir / "t031.jsonl"
        t023_p = s_dir / "t023.jsonl"
        t041_p = s_dir / "matched.json"

        train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
        val_p.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
        t031_p.write_text("\n".join(json.dumps(r) for r in t031_rows) + "\n", encoding="utf-8")
        t023_p.write_text("\n".join(json.dumps(r) for r in t023_rows) + "\n", encoding="utf-8")
        t041_p.write_text(
            json.dumps({"selfbuilt": {"D_our_train": {"orig": [{"matched_refs": [{"row_refs": [["src-3", "orig"]]}]}]}}}),
            encoding="utf-8",
        )
        return train_p, val_p, t041_p, t031_p, t023_p

    def test_4_and_5_gap_leakage_dedup_and_zero_text_privacy(self) -> None:
        tp, vp, m41, t31, t23 = self._make_synthetic_corpus(inject_val_overlap=True)
        with self.assertRaises(AssertionError):
            run_gap_analysis(
                train_path=tp, val_path=vp, t041_matched_ids_path=m41,
                t031_pretest_path=t31, t023_measured_path=t23,
                out_dir=self.root / "bad_gaps",
                expected_t031_prefix=None, expected_t023_prefix=None,
            )

        tp, vp, m41, t31, t23 = self._make_synthetic_corpus(inject_val_overlap=False)
        gap_dir = self.root / "gaps"
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            summary = run_gap_analysis(
                train_path=tp, val_path=vp, t041_matched_ids_path=m41,
                t031_pretest_path=t31, t023_measured_path=t23,
                out_dir=gap_dir,
                expected_t031_prefix=None, expected_t023_prefix=None,
                trial_per_band=1, trial_seed=42,
            )
        self.assertEqual(summary["remaining_pool_sources"], 3)
        self.assertEqual(summary["missing_direction_count_hist"], {"missing_0": 1, "missing_1": 0, "missing_2": 1, "missing_3": 1})
        self.assertEqual(summary["gaps_by_band"], {"easier": 1, "mixed": 2, "harder": 2})

        easier_txt = (gap_dir / "inputs" / "sources_easier.jsonl").read_text(encoding="utf-8")
        easier_rec = json.loads(easier_txt.splitlines()[0])
        self.assertEqual(easier_rec["paper_transfers"], [])
        self.assertEqual(easier_rec["direction_band"], "easier")
        self.assertEqual(os.stat(gap_dir / "inputs" / "sources_easier.jsonl").st_mode & 0o777, 0o600)

        gaps_json_txt = (gap_dir / "gaps_summary.json").read_text(encoding="utf-8")
        for blob in (gaps_json_txt, out_buf.getvalue()):
            self.assertNotIn("SENTINEL_PROB", blob)
            self.assertNotIn("SENTINEL_ANS", blob)

        bundle_dir = self.root / "t021_bundle"
        bundle_dir.mkdir()
        test_q = "Find all integers n such that n^2 + 3n + 7 is divisible by 11 and distinct prime p."
        (bundle_dir / "selfbuilt_eval_inputs_1489.jsonl").write_text(
            json.dumps({"source_id": "tb1", "problem": test_q, "transfer_problem": "Another selfbuilt test problem alpha beta gamma."}) + "\n",
            encoding="utf-8",
        )
        author_p = self.root / "author494.jsonl"
        author_p.write_text(
            json.dumps({"source_id": "a1", "problem": "Author test original problem zeta theta.", "transfer_problem": "Author test transfer problem omega."}) + "\n",
            encoding="utf-8",
        )

        exp_easy = self.root / "exp_easy.jsonl"
        exp_mix = self.root / "exp_mix.jsonl"
        exp_hard = self.root / "exp_hard.jsonl"

        def make_exp_row(sid, cid, q, ans="42", corr=12):
            return json.dumps({
                "source": {"source_id": sid, "source_row_index": 0},
                "candidate": {"candidate_id": cid, "origin": "self_generated", "question": q, "answer": ans},
                "complete": True, "correct": corr, "known_n": 16,
            })

        near_test_q = "Find all integers n such that n^2 + 3n + 7 is divisible by 11 and distinct prime q."
        self.assertTrue(is_pair_overlap(test_q, near_test_q))

        exp_easy.write_text(
            make_exp_row("src-0", "train-0-proposal-1-c1", "Clean novel easy math question SENTINEL_ROLLOUT_999 unique one.", corr=14) + "\n"
            + make_exp_row("src-0", "train-0-proposal-2-c1", near_test_q, corr=13) + "\n",
            encoding="utf-8",
        )
        exp_mix.write_text(
            make_exp_row("src-1", "train-1-proposal-1-c1", "existing easy var 1", corr=8) + "\n"
            + make_exp_row("src-0", "train-0-proposal-1-c1", "Clean novel mixed math question completely distinct second.", corr=8) + "\n",
            encoding="utf-8",
        )
        exp_hard.write_text(
            make_exp_row("src-0", "train-0-proposal-1-c1", "Clean novel harder math question completely distinct third.", corr=2) + "\n",
            encoding="utf-8",
        )

        merged_out = self.root / "merged.jsonl"
        merged_sum = self.root / "merge_summary.json"
        msum = merge_and_dedup_exports(
            export_paths={"easier": exp_easy, "mixed": exp_mix, "harder": exp_hard},
            bundle_dir=bundle_dir,
            author494_parquet=author_p,
            val_path=vp,
            t031_pretest_path=t31,
            t023_measured_path=t23,
            pool_source_ids={"src-0", "src-1", "src-2"},
            out_jsonl=merged_out,
            summary_json=merged_sum,
            input_paths={
                "easier": gap_dir / "inputs" / "sources_easier.jsonl",
                "mixed": gap_dir / "inputs" / "sources_mixed.jsonl",
                "harder": gap_dir / "inputs" / "sources_harder.jsonl",
            },
        )
        self.assertEqual(msum["accepted_total"], 3)
        self.assertEqual(msum["excluded_test_dev_total"], 1)
        self.assertEqual(msum["excluded_same_source_total"], 1)
        self.assertEqual(msum["unfilled_direction_gaps"], 2)
        merged_rows = [json.loads(ln) for ln in merged_out.read_text(encoding="utf-8").splitlines()]
        cids = [r["candidate"]["candidate_id"] for r in merged_rows]
        self.assertEqual(cids, [
            "easier-qwen4-train-0-proposal-1-c1",
            "mixed-qwen4-train-0-proposal-1-c1",
            "harder-qwen4-train-0-proposal-1-c1",
        ])
        msum_txt = merged_sum.read_text(encoding="utf-8")
        self.assertNotIn("SENTINEL", msum_txt)

    def test_5_calibration_runner_and_spotcheck_privacy_and_gates(self) -> None:
        items = [
            {
                "item_key": f"k{i}",
                "source_id": f"s{i}",
                "variant_id": "v1",
                "rollout_index": i,
                "question": f"SENTINEL_PROB_CAL_{i}",
                "answer": f"SENTINEL_ANS_CAL_{i}",
                "student_text": f"SENTINEL_ROLLOUT_CAL_{i} \\boxed{{{i}}}",
                "finish_reason": "stop",
                "agnes_verdict": (i % 2 == 0),
                "hybrid_verdict": (i % 2 == 0),
                "rule_verdict": False,
            }
            for i in range(10)
        ]

        def fake_cal_api(base, key, model, prompt, *, thinking, temperature=0, limit=8192):
            self.assertFalse(thinking)
            idx = int(prompt.split("SENTINEL_PROB_CAL_")[1].split('"')[0])
            dec = "correct" if idx % 2 == 0 else "incorrect"
            return {"final_answer_complete": "yes", "decision": dec, "student_final_answer": str(idx), "reason": "ok"}, {}

        cal_sum = run_calibration(
            items=items, api_base="http://127.0.0.1:9000/v1", api_model="qwen4-35b-a3b",
            api_key="k", out_dir=self.root / "cal", workers=4, api_caller=fake_cal_api,
        )
        self.assertTrue(cal_sum["passed"])
        self.assertEqual(cal_sum["vs_agnes_unk_as_false"]["agreement"], 1.0)
        self.assertNotIn("SENTINEL", (self.root / "cal" / "calibration_summary.json").read_text(encoding="utf-8"))

        inp_e = self.root / "in_e.jsonl"
        inp_m = self.root / "in_m.jsonl"
        inp_h = self.root / "in_h.jsonl"
        for b, ip in (("easier", inp_e), ("mixed", inp_m), ("harder", inp_h)):
            ip.write_text(
                json.dumps({
                    "source_id": f"src-{b}",
                    "source_row_index": 0,
                    "source_split": "train",
                    "problem": f"SENTINEL_PROB_RUN_{b}",
                    "answer": "7",
                    "direction_band": b,
                    "paper_transfers": [],
                }) + "\n",
                encoding="utf-8",
            )

        def fake_request_json(url, body, key, *, timeout=900):
            if body["model"] == "student-8b":
                return {
                    "model": "student-8b",
                    "choices": [{"finish_reason": "stop", "message": {"content": r"SENTINEL_ROLLOUT_STU \boxed{7}"}}],
                    "usage": {"completion_tokens": 5},
                }, [200]
            prompt = body["messages"][0]["content"]
            if prompt.startswith("Create one mathematics transfer question."):
                obj = {"construction_status": "proposed", "question": "SENTINEL_CAND_Q", "answer": "7", "solution": "7", "notes": "n"}
            elif prompt.startswith("Independently solve the candidate."):
                obj = {"solvability": "solvable", "independent_answer": "7", "independent_solution": "7", "core_relation": "related", "direct_repeat": "no", "explanation": "ok"}
            else:
                obj = {"final_answer_complete": "yes", "decision": "correct", "student_final_answer": "7", "reason": "ok"}
            return {
                "model": body["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(obj)}}],
                "usage": {"completion_tokens": 10},
            }, [200]

        with patch.object(p, "request_json", side_effect=fake_request_json):
            rsum, r_rc = run_queues(
                band_inputs={"easier": inp_e, "mixed": inp_m, "harder": inp_h},
                run_dir=self.root / "trial_run",
                api_base="http://127.0.0.1:9000/v1",
                api_model="qwen4-35b-a3b",
                student_base="http://127.0.0.1:9001/v1",
                student_model="student-8b",
                api_key="local-qwen4",
                api_workers=32,
                student_workers=8,
                sample_gpu_telemetry=False,
                lock_path=self.root / 'api.lock',
            )
        self.assertEqual(r_rc, 0)
        self.assertEqual(rsum["total_tech_failures"], 0)
        self.assertEqual(rsum["by_band"]["easier"]["complete_candidates"], 1)
        self.assertNotIn("SENTINEL", (self.root / "trial_run" / "runner_summary.json").read_text(encoding="utf-8"))

        sc_sum, sc_rc = run_spotcheck(
            export_paths=[
                self.root / "trial_run" / "easier" / "export_easier.jsonl",
                self.root / "trial_run" / "mixed" / "export_mixed.jsonl",
                self.root / "trial_run" / "harder" / "export_harder.jsonl",
            ],
            judge_base="http://127.0.0.1:9002/v1",
            judge_model="judge-local",
            api_base="http://127.0.0.1:9000/v1",
            api_model="qwen4-35b-a3b",
            api_key="local-qwen4",
            out_dir=self.root / "spot",
            solver_fn=lambda q: r"\boxed{7}",
            rule_fn=lambda pred, ref: ref in pred,
            equiv_fn=lambda q, ref, sol: True,
        )
        self.assertEqual(sc_rc, 0)
        self.assertEqual(sc_sum["hybrid_match_rate"], 1.0)
        self.assertNotIn("SENTINEL", (self.root / "spot" / "spotcheck_27b_summary.json").read_text(encoding="utf-8"))


    def test_6_serving_proxy_cli_modes(self) -> None:
        g1 = proxy_parse_args(["--host", "127.0.0.1", "--port", "9100", "--backends", "http://127.0.0.1:9001", "http://127.0.0.1:9002", "--log-jsonl", str(self.root / "p.jsonl")])
        self.assertEqual(len(g1), 1)
        self.assertEqual(g1[0][1], 9100)
        g2 = proxy_parse_args(["--work", str(self.root), "--student-port", "9101", "--student-backends", "http://127.0.0.1:8001", "--judge-port", "9102", "--judge-backends", "http://127.0.0.1:8002"])
        self.assertEqual(len(g2), 2)


    def test_7_client_json_parser_latex_fences_prose_and_control_chars(self) -> None:
        # Stage 0 #6: 9 LaTeX commands bare vs fenced must match char-for-char; real \n stays \n; control chars fail.
        expected_latex = (
            r"\frac{1}{2} + \beta \neq \theta \times \text{val} "
            r"\right) \nabla f \binom{n}{k}"
        )
        raw_inner = (
            r'{"question": "\frac{1}{2} + \beta \neq \theta \times \text{val} '
            r'\right) \nabla f \binom{n}{k}", "notes": "line1\n line2"}'
        )
        variants = [
            raw_inner,
            "```json\n" + raw_inner + "\n```",
            "``` JSON\n" + raw_inner + "\n```\nTrailing explanation note.",
            "Here is the JSON result:\n" + raw_inner + "\nHope this helps!",
            "```json " + raw_inner + " ``` extra note",
        ]
        parsed_results = []
        seen_bodies = []
        for payload_text in variants:
            def fake_req(url, body, key, *, timeout=900):
                seen_bodies.append(body)
                return {
                    "model": body["model"],
                    "choices": [{"finish_reason": "stop", "message": {"content": payload_text}}],
                    "usage": {"total_tokens": 12},
                }, [200]

            with patch.object(p, "request_json", side_effect=fake_req):
                val, meta = p.api_message("http://127.0.0.1:9000/v1", "test-api-key", "qwen4-35b-a3b", "hi", thinking=False)
            parsed_results.append(val)
            self.assertEqual(val["question"], expected_latex)
            self.assertEqual(val["notes"], "line1\n line2")
            self.assertNotIn("response_format", seen_bodies[-1])
            self.assertIn("parse_info", meta)

        for r in parsed_results[1:]:
            self.assertEqual(r, parsed_results[0])

        # Control chars in parsed JSON strings (\x08, \x0c, \t, \r) must fail as protocol error.
        bad_payloads = [
            r'{"a": "x\b 1"}',
            r'{"a": "x\f 1"}',
            r'{"a": "x\t 1"}',
            r'{"a": "x\r 1"}',
            r'{"a": "x\u0008y"}',
            r'{"a": "x\u000cy"}',
            '{"a": "x\x08y"}',
            '{"a": "x\x0cy"}',
        ]
        for bad_text in bad_payloads:
            def fake_bad_req(url, body, key, *, timeout=900):
                return {
                    "model": body["model"],
                    "choices": [{"finish_reason": "stop", "message": {"content": bad_text}}],
                    "usage": {"total_tokens": 5},
                }, [200]

            with patch.object(p, "request_json", side_effect=fake_bad_req):
                with self.assertRaises(p.UnknownOutcome) as ctx:
                    p.api_message("http://127.0.0.1:9000/v1", "test-api-key", "qwen4-35b-a3b", "hi", thinking=False)
            self.assertEqual(str(ctx.exception), "unparseable_content")
            if bad_text.startswith('{"a": "x\\'):
                self.assertEqual(ctx.exception.receipt.get("parse_error"), "control_char")
            self.assertEqual(cli.api_outcome(ctx.exception), "protocol")

    def test_8_cpu_recheck_runner_parse_stats_and_weight_manifest(self) -> None:
        items = []
        cal_dir = self.root / "cal_recheck"
        cal_dir.mkdir(parents=True, exist_ok=True)
        receipts = []
        for idx in range(12):
            ag = (idx % 2 == 0)
            is_trunc = idx < 2
            it = {
                "item_key": f"s::v::{idx}",
                "source_id": "s",
                "variant_id": "v",
                "rollout_index": idx,
                "question": "q",
                "answer": "a",
                "student_text": "t",
                "finish_reason": "length" if is_trunc else "stop",
                "agnes_verdict": ag,
                "hybrid_verdict": ag,
                "rule_verdict": ag,
            }
            items.append(it)
            if idx < 10:
                receipts.append({
                    "item_key": it["item_key"],
                    "decision": "incorrect" if is_trunc else ("correct" if ag else "incorrect"),
                    "basis": "truncated_output" if is_trunc else "api",
                    "api_called": not is_trunc,
                    "tech_failed": False,
                    "agnes_verdict": ag,
                    "hybrid_verdict": ag,
                })
        (cal_dir / "calibration_receipts.jsonl").write_text(
            "\n".join(json.dumps(r) for r in receipts) + "\n", encoding="utf-8"
        )
        # Missing raw responses -> not blocked, computes api_only_subset (n=10) & truncated breakdown (n=2)
        s1, rc1 = run_cpu_recheck(
            items=items, calibration_dir=cal_dir, out_dir=self.root / "out1", min_rescued_agree_agnes=104
        )
        self.assertEqual(rc1, 0)
        self.assertEqual(s1["raw_responses_stored"], 0)
        self.assertEqual(s1["api_only_subset"]["n"], 10)
        self.assertEqual(sum(s1["truncated_854_vs_agnes"].values()), 2)

        # Stored raw responses where reparsed verdict disagrees with hybrid -> blocked (rc=2)
        for idx in (10, 11):
            ag = items[idx]["agnes_verdict"]
            receipts.append({
                "item_key": items[idx]["item_key"],
                "decision": "unknown",
                "basis": "tech_failed",
                "api_called": True,
                "tech_failed": True,
                "raw_content": "```json\n" + json.dumps({
                    "final_answer_complete": "yes",
                    "decision": "incorrect" if ag else "correct",
                    "student_final_answer": r"\frac{1}{2}",
                    "reason": "ok",
                }).replace("\\\\", "\\") + "\n``` trailing",
            })
        (cal_dir / "calibration_receipts.jsonl").write_text(
            "\n".join(json.dumps(r) for r in receipts) + "\n", encoding="utf-8"
        )
        s2, rc2 = run_cpu_recheck(
            items=items, calibration_dir=cal_dir, out_dir=self.root / "out2", min_rescued_agree_agnes=104
        )
        self.assertEqual(rc2, 2)
        self.assertEqual(s2["raw_responses_stored"], 2)
        self.assertEqual(s2["rescued_count"], 2)

        # Local sha256 manifest verifies against tree lfs.oid (ignoring xetHash) & handles offline fallback
        mdir = self.root / "fake_model"
        mdir.mkdir()
        (mdir / "config.json").write_text("{}", encoding="utf-8")
        shard_bytes = b"safetensors-dummy"
        (mdir / "model.safetensors").write_bytes(shard_bytes)
        shard_sha = hashlib.sha256(shard_bytes).hexdigest()
        fake_tree = [
            {"type": "file", "path": "config.json", "size": 2},
            {
                "type": "file",
                "path": "model.safetensors",
                "size": len(shard_bytes),
                "lfs": {"oid": shard_sha, "size": len(shard_bytes)},
                "xetHash": "0" * 64,
            },
        ]
        with patch("tools.qwen4_datagen.qwen4_model_setup._fetch_hf_tree_with_source", return_value=(fake_tree, "mock_tree")):
            man = compute_local_sha256_manifest(target_dir=mdir, out_path=self.root / "man.json")
        self.assertTrue(man["ok"])
        self.assertEqual(man["file_count"], 2)
        self.assertEqual(man["remote_verified_count"], 1)

        from tools.qwen4_datagen.qwen4_model_setup import _fetch_hf_tree_with_source
        with patch("urllib.request.urlopen", side_effect=RuntimeError("429")):
            cached_tree, cached_src = _fetch_hf_tree_with_source("https://hf-mirror.com", "Qwen/Qwen4-35B-A3B")
        self.assertEqual(cached_src, "bundled_hf_tree_cache")
        self.assertEqual(len([e for e in cached_tree if e.get("type") == "file"]), 55)

        # Runner per-stage parse_rescued / control_char_rejected / parse_failed accounting
        inp_e = self.root / "r_e.jsonl"
        inp_m = self.root / "r_m.jsonl"
        inp_h = self.root / "r_h.jsonl"
        inp_e.write_text(
            json.dumps({
                "source_id": "rs-1", "source_row_index": 0, "source_split": "train",
                "problem": "p", "answer": "7", "direction_band": "easier", "paper_transfers": [],
            }) + "\n", encoding="utf-8",
        )
        inp_m.write_text("", encoding="utf-8")
        inp_h.write_text("", encoding="utf-8")

        def fake_parse_telemetry_req(url, body, key, *, timeout=900):
            prompt = body["messages"][0]["content"]
            if prompt.startswith("Create one mathematics transfer question."):
                # Fenced + LaTeX single-backslash -> rescued!
                content = (
                    "```json\n"
                    r'{"construction_status": "proposed", "question": "Compute \frac{1}{2}", '
                    r'"answer": "7", "solution": "\beta", "notes": "ok"}'
                    "\n``` trailing"
                )
            elif prompt.startswith("Independently solve the candidate."):
                # Control char \b inside string -> control_char_rejected!
                content = r'{"solvability": "solvable", "independent_answer": "7\b 1", "independent_solution": "7", "core_relation": "related", "direct_repeat": "no", "explanation": "ok"}'
            else:
                content = "{}"
            return {
                "model": body["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"completion_tokens": 8},
            }, [200]

        with patch.object(p, "request_json", side_effect=fake_parse_telemetry_req):
            rsum2, r_rc2 = run_queues(
                band_inputs={"easier": inp_e, "mixed": inp_m, "harder": inp_h},
                run_dir=self.root / "trial_parse_tel",
                api_base="http://127.0.0.1:9000/v1",
                api_model="qwen4-35b-a3b",
                student_base="http://127.0.0.1:9001/v1",
                student_model="student-8b",
                api_key="test-api-key",
                api_workers=32,
                student_workers=2,
                sample_gpu_telemetry=False,
                lock_path=self.root / "api2.lock",
            )
        self.assertEqual(r_rc2, 2)
        gen_st = rsum2["aggregate_stages"]["generate"]
        rev_st = rsum2["aggregate_stages"]["review"]
        self.assertEqual(gen_st["parse_rescued"], 1)
        self.assertEqual(gen_st["parse_failed"], 0)
        self.assertEqual(rev_st["parse_failed"], 1)
        self.assertEqual(rev_st["control_char_rejected"], 1)

    def test_9_inbox8_and_9_whitelist_strict_first_limits_hybrid_and_rewrite_audit(self) -> None:
        # 1) Inbox #8 #4: \nThe -> real newline; whitelisted LaTeX + \b/\f -> LaTeX; clean valid JSON untouched
        def _call_msg(txt: str):
            def fake_req(url, body, key, *, timeout=900):
                return {
                    "model": body["model"],
                    "choices": [{"finish_reason": "stop", "message": {"content": txt}}],
                    "usage": {"completion_tokens": 10},
                }, [200]
            with patch.object(p, "request_json", side_effect=fake_req):
                return p.api_message("http://127.0.0.1:9000/v1", "test-api-key", "qwen4-35b-a3b", "hi", thinking=False)

        v_nl, m_nl = _call_msg(r'{"s": "\nThe answer"}')
        self.assertEqual(v_nl["s"], "\nThe answer")
        self.assertFalse(m_nl["parse_info"]["used_repair"])
        self.assertFalse(m_nl["parse_info"]["repaired_backslashes"])

        # All 10 commands required by Inbox #8 #4
        v_ltx, _ = _call_msg(
            r'{"s": "\neq \nabla \nu \theta \times \text{a} \right) \frac{1}{2} \beta \binom{n}{k}"}'
        )
        self.assertEqual(
            v_ltx["s"],
            r"\neq \nabla \nu \theta \times \text{a} \right) \frac{1}{2} \beta \binom{n}{k}",
        )

        # Clean valid JSON matches json.loads verbatim and does not invoke repair
        clean_raw = r'{"s": "Line 1.\nThe answer is \\frac{1}{2} and \\neq 0."}'
        v_clean, m_clean = _call_msg(clean_raw)
        self.assertEqual(v_clean, json.loads(clean_raw))
        self.assertFalse(m_clean["parse_info"]["used_repair"])

        # Exact reproduction example from Inbox #8: both \nThe and \neq are right
        v_mix, m_mix = _call_msg(r'{"s": "Step 1.\nThe value is $x\neq 2$."}')
        self.assertEqual(v_mix["s"], "Step 1.\nThe value is $x\\neq 2$.")
        self.assertTrue(m_mix["parse_info"]["used_repair"])

        # Non-whitelisted \t+word or \r+word stays control char -> rejected
        for bad in (r'{"a": "x\tword"}', r'{"a": "x\rword"}'):
            with self.assertRaises(p.UnknownOutcome) as ctx:
                _call_msg(bad)
            self.assertEqual(ctx.exception.receipt.get("parse_error"), "control_char")

        # 2) Inbox #9: generate/review/equivalence pass limit=24576; grade keeps 4096; api_message default stays 8192
        self.assertEqual(inspect.signature(p.api_message).parameters["limit"].default, 8192)
        seen_limits = []

        def fake_stage_req(url, body, key, *, timeout=900):
            seen_limits.append((body["messages"][0]["content"][:18], body["max_tokens"]))
            prompt = body["messages"][0]["content"]
            if prompt.startswith("Create one"):
                obj = {"construction_status": "proposed", "question": "Q", "answer": "2", "solution": "2", "notes": "n"}
            elif prompt.startswith("Independently solve"):
                obj = {"solvability": "solvable", "independent_answer": "3", "independent_solution": "3", "core_relation": "related", "direct_repeat": "no", "explanation": "ok"}
            elif prompt.startswith("Compare these two"):
                obj = {"equivalence": "yes", "reason": "ok"}
            else:
                obj = {"final_answer_complete": "yes", "decision": "correct", "student_final_answer": "2", "reason": "ok"}
            return {
                "model": body["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(obj)}}],
                "usage": {"completion_tokens": 9000 if prompt.startswith("Create one") else 200},
            }, [200]

        from stream_train.store import Store
        st = Store(self.root / "lim.sqlite")
        cfg = {"api_base": "http://127.0.0.1:9000/v1", "api_model": "qwen4-35b-a3b", "namespace": "ns", "student_base": "http://127.0.0.1:9001/v1", "student_model": "s8"}
        src_obj = {"source_id": "s1", "source_row_index": 0, "source_split": "train", "problem": "p", "answer": "2", "direction_band": "easier"}
        st.enqueue("g1", "generate", {"source": src_obj, "proposal": 1, "feedback": []})
        with patch.object(p, "request_json", side_effect=fake_stage_req):
            cli.run_one(st, cfg, "test-api-key", ["generate"])
            cli.run_one(st, cfg, "test-api-key", ["review"])
            cli.run_one(st, cfg, "test-api-key", ["equivalence"])
            st.enqueue("gr1", "grade", {"candidate": {"question": "Q", "answer": "2"}, "student": {"text": r"\boxed{2}", "finish_reason": "stop"}})
            cli.run_one(st, cfg, "test-api-key", ["grade"])
        self.assertEqual([lim for _, lim in seen_limits], [24576, 24576, 24576, 4096])

        # Verify token distribution helper on runner.py + rewrite audit on sqlite
        from tools.qwen4_datagen.runner import _token_dist_stats
        td = _token_dist_stats([100, 200, 9000, 12000])
        self.assertEqual(td["completion_tokens_gt_8192"], 2)
        self.assertEqual(td["completion_tokens_max"], 12000)

        tdir = self.root / "rw_trial"
        (tdir / "easier").mkdir(parents=True)
        st2 = Store(tdir / "easier" / "queue.sqlite")
        st2.enqueue("g_nl", "generate", {"source": src_obj, "proposal": 1})
        st2.claim(["generate"])
        st2.finish("g_nl", {"meta": {"parse_info": {"repaired_backslashes": True}, "raw_response": {"choices": [{"message": {"content": r'{"a": "Line1\nThe"}'}}]}}})
        st2.enqueue("r_ltx", "review", {"source": src_obj})
        st2.claim(["review"])
        st2.finish("r_ltx", {"meta": {"parse_info": {"repaired_backslashes": True}, "raw_response": {"choices": [{"message": {"content": r'{"a": "Step\nLet $x\neq 1$."}'}}]}}})
        rw = audit_trial_rewrites(tdir, self.root / "rw_out")
        self.assertEqual(rw["per_stage"]["generate"]["records_only_newline_or_tab_word"], 1)
        self.assertEqual(rw["per_stage"]["review"]["records_both_latex_and_newline_or_tab_word"], 1)
        self.assertEqual(rw["per_stage"]["review"]["occurrences_latex_or_invalid_escape"], 1)
        self.assertEqual(rw["per_stage"]["review"]["occurrences_newline_word_corrupted"], 1)

        # 3) Hybrid disagreement breakdown & gate vs Agnes reference
        items = []
        ans_forms = ["42", r"\frac{3}{4}", "[1, 5)", "12 cm", r"\sqrt{2}"]
        for idx in range(200):
            hy = (idx % 2 == 0)
            rule = hy and (idx % 4 == 0)
            items.append({
                "item_key": f"s::v::{idx}",
                "source_id": "s",
                "variant_id": "v",
                "rollout_index": idx,
                "question": "q",
                "answer": ans_forms[idx % len(ans_forms)],
                "student_text": "t",
                "finish_reason": "stop",
                "agnes_verdict": not hy,  # Agnes opposite; hybrid gate must still PASS!
                "hybrid_verdict": hy,
                "rule_verdict": rule,
            })

        def fake_cal_hy(api_base, api_key, api_model, prompt, *, thinking=False, limit=4096):
            # Disagree on idx 0 (rule_true_qwen4_false, integer) and idx 1 (both_false_qwen4_true, fraction)
            idx = int(prompt.split("s::v::")[1].split('"')[0]) if "s::v::" in prompt else 0
            return {"final_answer_complete": "yes", "decision": "correct" if idx % 2 == 0 else "incorrect", "student_final_answer": "1", "reason": "ok"}, {}

        # Inject item_key in student_text for deterministic idx extraction cleanly
        for idx, it in enumerate(items):
            it["student_text"] = f"ID={idx} \\boxed{{1}}"

        def fake_cal_hy2(api_base, api_key, api_model, prompt, *, thinking=False, limit=4096):
            idx = int(prompt.split("ID=")[1].split()[0])
            hy = (idx % 2 == 0)
            if idx == 0:
                dec = "incorrect"  # rule_true_qwen4_false (42 -> integer)
            elif idx == 1:
                dec = "correct"    # both_false_qwen4_true (\frac{3}{4} -> fraction)
            else:
                dec = "correct" if hy else "incorrect"
            return {"final_answer_complete": "yes", "decision": dec, "student_final_answer": "1", "reason": "ok"}, {}

        csum = run_calibration(
            items=items, api_base="http://127.0.0.1:9000/v1", api_model="qwen4-35b-a3b",
            api_key="test-api-key", out_dir=self.root / "cal_hy", workers=4, api_caller=fake_cal_hy2,
        )
        self.assertTrue(csum["passed"])
        self.assertEqual(csum["gate_target"], "t023_hybrid")
        bd = csum["hybrid_disagreement_breakdown"]
        self.assertEqual(bd["total_disagreements"], 2)
        self.assertEqual(bd["rule_true_qwen4_false_count"], 1)
        self.assertEqual(bd["by_hybrid_source"]["rule_true_qwen4_false"], 1)
        self.assertEqual(bd["by_hybrid_source"]["both_false_qwen4_true"], 1)
        self.assertEqual(bd["by_answer_form"]["integer"], 1)
        self.assertEqual(bd["by_answer_form"]["fraction"], 1)


    def test_10_inbox10_and_11_truncation_guard_spotcheck_and_cpu_checks(self) -> None:
        from unittest import mock
        from tools.qwen4_datagen import spotcheck_27b as sc
        from tools.qwen4_datagen import cpu_post_stage1_checks as cpuc
        from tools.qwen4_datagen import qwen4_model_setup as ms

        # 1. Truncated generate output (finish_reason='length') must NEVER enter JSON parsing or candidate pipeline
        valid_but_truncated = {
            "id": "cmp_trunc",
            "model": "qwen4-35b-a3b",
            "usage": {"completion_tokens": 24576},
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": json.dumps(
                            {
                                "construction_status": "proposed",
                                "question": "Q",
                                "answer": "42",
                                "solution": "S",
                                "notes": "N",
                            }
                        )
                    },
                }
            ],
        }
        with mock.patch.object(p, "request_json", return_value=(valid_but_truncated, [200])), mock.patch.object(
            p, "parse_json_response", wraps=p.parse_json_response
        ) as spy_parse:
            with self.assertRaises(p.UnknownOutcome) as ctx:
                p.api_message(
                    "http://127.0.0.1:9000/v1", "k", "qwen4-35b-a3b", "prompt", thinking=True, temperature=0.6, limit=24576
                )
            self.assertEqual(str(ctx.exception), "incomplete_response")
            spy_parse.assert_not_called()

        # Verify generate()'s explicit assert triggers if a caller/mock returns finish_reason='length'
        with mock.patch.object(
            p,
            "api_message",
            return_value=(
                {
                    "construction_status": "proposed",
                    "question": "Q",
                    "answer": "1",
                    "solution": "S",
                    "notes": "N",
                },
                {"finish_reason": "length", "raw_response": valid_but_truncated},
            ),
        ):
            with self.assertRaises(AssertionError):
                p.generate(
                    None,
                    None,
                    {"source": {"source_id": "s1", "origin": "self_generated"}, "proposal": 1, "feedback": []},
                    {"api_base": "http://127.0.0.1:9000/v1", "api_model": "qwen4-35b-a3b"},
                    "k",
                )

        # Verify end-to-end in cli.run_one(): truncated generate ends in state='unknown' and creates 0 review/student/grade jobs
        from stream_train.store import Store

        db = self.root / "trunc_guard.sqlite"
        store = Store(db)
        src_obj = {
            "source_id": "src_trunc_1",
            "source_row_index": 0,
            "source_split": "train",
            "problem": "src q",
            "answer": "10",
            "direction_band": "mixed",
        }
        jid = p.job_id("generate", [src_obj["source_id"], 1])
        store.enqueue(jid, "generate", {"source": src_obj, "proposal": 1, "feedback": []})
        cfg = {
            "namespace": "test-trunc",
            "api_base": "http://127.0.0.1:9000/v1",
            "api_model": "qwen4-35b-a3b",
            "student_base": "http://127.0.0.1:9001/v1",
            "student_model": "qwen3-8b",
        }
        with mock.patch.object(p, "request_json", return_value=(valid_but_truncated, [200])), mock.patch.object(
            p, "parse_json_response"
        ) as spy_parse2:
            self.assertTrue(cli.run_one(store, cfg, "k", ["generate"]))
            spy_parse2.assert_not_called()
        with store.connect() as conn:
            gen_row = conn.execute("SELECT state, result FROM jobs WHERE id=?", (jid,)).fetchone()
            self.assertEqual(gen_row[0], "unknown")
            self.assertEqual(json.loads(gen_row[1])["reason"], "incomplete_response")
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM jobs WHERE kind='review'").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM jobs WHERE kind='student'").fetchone()[0], 0)

        # 2. spotcheck_27b: verify solve_one_27b payload + retry once on truncation / missing answer,
        # unsolved excluded from denominator, rule_only >= 0.95 gate, zero leaked text in summary/mismatches
        captured_bodies = []

        def fake_req(url, body, key, timeout=1800):
            captured_bodies.append(body)
            return {"choices": [{"finish_reason": "length", "message": {"content": "cut off"}}]}, [200]

        with mock.patch.object(p, "request_json", side_effect=fake_req):
            vis0, reason0 = sc.solve_one_27b("Q", judge_base="http://127.0.0.1:9002/v1", judge_model="judge-local", max_tokens=30000)
        self.assertEqual(vis0, "")
        self.assertEqual(reason0, "truncated:length")
        self.assertEqual(captured_bodies[0]["max_tokens"], 30000)
        self.assertTrue(captured_bodies[0]["chat_template_kwargs"]["enable_thinking"])

        export_path = self.root / "spot_export.jsonl"
        rows = []
        for i in range(21):
            rows.append(
                {
                    "complete": True,
                    "source": {
                        "source_id": f"sid_{i}",
                        "direction_band": "easier" if i < 7 else ("mixed" if i < 14 else "harder"),
                    },
                    "candidate": {
                        "candidate_id": f"cid_{i}",
                        "origin": "self_generated",
                        "question": f"SENTINEL_QUESTION_{i}",
                        "answer": str(i + 10),
                    },
                }
            )
        export_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        attempts_seen = {}

        def fake_solver_ok(question):
            idx = int(question.split("_")[-1])
            attempts_seen[idx] = attempts_seen.get(idx, 0) + 1
            att = attempts_seen[idx]
            if idx == 0:
                if att == 1:
                    return "", "truncated:length"
                return "\\boxed{10}", None
            if idx == 1:
                return "", "no_extractable_answer"
            if idx == 2:
                return "\\boxed{999}", None
            return f"\\boxed{{{idx + 10}}}", None

        import threading

        self.assertEqual(
            sc._last_boxed_only(r"Earlier \boxed{1}. Final \boxed{\frac{2}{4}}."),
            r"\boxed{\frac{2}{4}}",
        )
        self.assertEqual(sc._remove_boxed(r"\boxed{\frac{2}{4}}"), r"\frac{2}{4}")

        def main_thread_rule(pred: str, ref: str) -> bool:
            self.assertIs(threading.current_thread(), threading.main_thread())
            return ref in pred

        sum_pass, rc_pass = sc.run_spotcheck(
            export_paths=[export_path],
            judge_base="http://127.0.0.1:9002/v1",
            judge_model="judge-local",
            out_dir=self.root / "spot_pass",
            sample_n=50,
            seed=42,
            max_tokens=30000,
            max_attempts=2,
            rule_only=True,
            min_agree_rate=0.95,
            solver_fn=fake_solver_ok,
            rule_fn=main_thread_rule,
        )
        self.assertEqual(rc_pass, 0)
        self.assertTrue(sum_pass["passed"])
        self.assertEqual(sum_pass["sampled_count"], 21)
        self.assertEqual(sum_pass["solved_count"], 20)
        self.assertEqual(sum_pass["solved_on_attempt_1"], 19)
        self.assertEqual(sum_pass["solved_on_attempt_2"], 1)
        self.assertEqual(sum_pass["unsolved_count"], 1)
        self.assertEqual(sum_pass["rule_match"], 19)
        self.assertAlmostEqual(sum_pass["rule_match_rate"], 0.95, places=6)
        self.assertEqual(len(sum_pass["mismatches"]), 1)
        self.assertEqual(
            set(sum_pass["mismatches"][0].keys()),
            {"candidate_id", "source_id", "direction_band", "answer_form", "attempts_used"},
        )
        self.assertEqual(sum_pass["mismatches"][0]["candidate_id"], "cid_2")
        summary_text = (self.root / "spot_pass" / "spotcheck_27b_summary.json").read_text(encoding="utf-8")
        self.assertNotIn("SENTINEL_QUESTION", summary_text)

        # Fail when solved agreement < 0.95 (add a 2nd mismatch -> 18/20 = 0.90)
        attempts_seen.clear()

        def fake_solver_fail(question):
            idx = int(question.split("_")[-1])
            if idx == 1:
                return "", "no_extractable_answer"
            if idx in (2, 3):
                return "\\boxed{999}", None
            return f"\\boxed{{{idx + 10}}}", None

        sum_fail, rc_fail = sc.run_spotcheck(
            export_paths=[export_path],
            judge_base="http://127.0.0.1:9002/v1",
            judge_model="judge-local",
            out_dir=self.root / "spot_fail",
            sample_n=50,
            seed=42,
            max_tokens=30000,
            max_attempts=2,
            rule_only=True,
            min_agree_rate=0.95,
            solver_fn=fake_solver_fail,
            rule_fn=lambda pred, ref: ref in pred,
        )
        self.assertEqual(rc_fail, 2)
        self.assertFalse(sum_fail["passed"])
        self.assertAlmostEqual(sum_fail["rule_match_rate"], 0.90, places=6)

        def boom_rule(pred: str, ref: str) -> bool:
            raise ValueError("signal only works in main thread")

        sum_err, rc_err = sc.run_spotcheck(
            export_paths=[export_path],
            judge_base="http://127.0.0.1:9002/v1",
            judge_model="judge-local",
            out_dir=self.root / "spot_err",
            sample_n=2,
            seed=42,
            max_tokens=30000,
            max_attempts=2,
            rule_only=True,
            min_agree_rate=0.95,
            solver_fn=lambda q: r"\boxed{10}",
            rule_fn=boom_rule,
        )
        self.assertEqual(rc_err, 2)
        self.assertEqual(sum_err["tech_failed"], 2)

        # 3. cpu_post_stage1_checks + check_gpus_idle(target_gpus=[4,5])
        cal_items = [
            {"item_key": "k0", "rule_verdict": True, "hybrid_verdict": True, "judge_27b_verdict": False, "agnes_verdict": False, "answer": "42"},
            {"item_key": "k1", "rule_verdict": True, "hybrid_verdict": True, "judge_27b_verdict": True, "agnes_verdict": False, "answer": "\\frac{1}{2}"},
            {"item_key": "k2", "rule_verdict": True, "hybrid_verdict": True, "judge_27b_verdict": True, "agnes_verdict": True, "answer": "7"},
        ]
        rec_p = self.root / "cal_rec.jsonl"
        rec_p.write_text(
            "\n".join(json.dumps({"item_key": k, "decision": "incorrect"}) for k in ("k0", "k1", "k2")) + "\n",
            encoding="utf-8",
        )
        ct = cpuc.cross_tab_rule_true_qwen4_false(items=cal_items, receipts_path=rec_p)
        self.assertEqual(ct["rule_true_qwen4_false_count"], 3)
        self.assertEqual(ct["both_27b_and_agnes_false"], 1)
        self.assertEqual(ct["both_27b_and_agnes_true"], 1)
        self.assertEqual(ct["cross_27b_x_agnes"]["27b=False|agnes=False"], 1)
        self.assertEqual(ct["cross_27b_x_agnes"]["27b=True|agnes=False"], 1)

        loop_tokens = ([10, 20, 30, 40, 50] * 400)[:2000]
        loop_stats = cpuc.compute_tail_repetition_stats(loop_tokens, tail_n=2000)
        self.assertTrue(loop_stats["is_looping"])
        self.assertGreater(loop_stats["ngram_50_repeated_token_coverage_ratio"], 0.9)
        self.assertGreater(loop_stats["ngram_20_dup_occurrence_ratio"], 0.9)

        clean_tokens = list(range(2000))
        clean_stats = cpuc.compute_tail_repetition_stats(clean_tokens, tail_n=2000)
        self.assertFalse(clean_stats["is_looping"])
        self.assertEqual(clean_stats["ngram_50_repeated_token_coverage_ratio"], 0.0)

        fake_smi = "\n".join(
            f"{idx}, GPU-UUID-{idx}, {20000 if idx < 4 else 0}, {50 if idx < 4 else 0}"
            for idx in range(8)
        )
        with mock.patch("subprocess.check_output", side_effect=[fake_smi, ""]):
            rep = ms.check_gpus_idle(target_gpus=[4, 5])
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["target_gpus"], [4, 5])


    def test_11_inbox12_and_13_hybrid_regrade_five_mismatches(self) -> None:
        import importlib.util
        import sys
        import types
        from unittest import mock
        from tools.qwen4_datagen import spotcheck_regrade_hybrid as srh

        hg_path = srh.resolve_hybrid_grader_path()
        self.assertTrue(hg_path.is_file())

        # Tampered file must fail sha256 check
        bad_hg = self.root / "bad_hybrid.py"
        bad_hg.write_text("# tampered\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            srh.load_t024_hybrid_grader_module(bad_hg)

        # Build 28 export rows (23 matched earlier + 5 mismatched earlier)
        export_path = self.root / "regrade_export.jsonl"
        rows = []
        mismatches = []
        for i in range(28):
            cid = f"cid_{i}"
            sid = f"sid_{i}"
            band = "easier" if i < 9 else ("mixed" if i < 19 else "harder")
            form = "interval_or_set" if i < 4 else ("other" if i == 4 else "integer")
            rows.append(
                {
                    "complete": True,
                    "source": {"source_id": sid, "direction_band": band},
                    "candidate": {
                        "candidate_id": cid,
                        "origin": "self_generated",
                        "question": f"SENTINEL_REGRADE_Q_{i}" if i < 5 else f"SENTINEL_UNTOUCHED_Q_{i}",
                        "answer": f"SENTINEL_ANS_{i}",
                    },
                }
            )
            if i < 5:
                mismatches.append(
                    {
                        "candidate_id": cid,
                        "source_id": sid,
                        "direction_band": band,
                        "answer_form": form,
                        "attempts_used": 1,
                    }
                )
        export_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        prior_sum_path = self.root / "prior_spotcheck_27b_summary.json"
        prior_sum_path.write_text(
            json.dumps(
                {
                    "sampled_count": 28,
                    "rule_match": 23,
                    "mismatches": mismatches,
                }
            ),
            encoding="utf-8",
        )

        # Provide offline eduardo.utils stub only when running without EduardoRL on PYTHONPATH (e.g. cu04)
        extra_mods = {}
        if importlib.util.find_spec("eduardo") is None:
            edu_pkg = types.ModuleType("eduardo")
            edu_utils = types.ModuleType("eduardo.utils")
            edu_utils.grade_math_answer = lambda sol, ref: {"acc": 0.0, "incorrect_format": 0}
            edu_pkg.utils = edu_utils
            extra_mods = {"eduardo": edu_pkg, "eduardo.utils": edu_utils}

        with mock.patch.dict(sys.modules, extra_mods):
            solved_questions = []

            def fake_solve_5(q: str):
                solved_questions.append(q)
                idx = int(q.split("_")[-1])
                return rf"Steps... \boxed{{{idx}}}", None

            # Case 1: 4 of 5 agree under LLM equiv -> 23 + 4 = 27/28 -> PASS (rc=0)
            async def fake_llm_4of5(messages):
                user_msg = messages[1]["content"]
                # Only item 4 fails equivalence; items 0..3 agree
                verdict = False if "SENTINEL_REGRADE_Q_4" in user_msg else True
                return json.dumps({"correct": verdict}), "stop"

            sum_ok, rc_ok = srh.run_regrade(
                prior_summary_path=prior_sum_path,
                export_paths=[export_path],
                judge_base="http://127.0.0.1:9002/v1",
                judge_model="judge-local",
                out_dir=self.root / "regrade_ok",
                hybrid_grader_path=hg_path,
                solver_fn=fake_solve_5,
                llm_caller=fake_llm_4of5,
                rule_grader=lambda sol, ref: {"acc": 0.0, "incorrect_format": 0},
            )
            self.assertEqual(rc_ok, 0)
            self.assertTrue(sum_ok["passed"])
            self.assertEqual(len(solved_questions), 5)
            self.assertTrue(all("UNTOUCHED" not in q for q in solved_questions))
            self.assertEqual(sum_ok["prior_rule_match"], 23)
            self.assertEqual(sum_ok["regraded_count"], 5)
            self.assertEqual(sum_ok["regraded_agreed"], 4)
            self.assertEqual(sum_ok["combined_hybrid_match"], 27)
            self.assertAlmostEqual(sum_ok["combined_hybrid_rate"], 27 / 28, places=6)
            self.assertEqual(len(sum_ok["remaining_mismatches"]), 1)
            rem = sum_ok["remaining_mismatches"][0]
            self.assertEqual(rem["candidate_id"], "cid_4")
            self.assertEqual(
                set(rem.keys()),
                {"candidate_id", "source_id", "direction_band", "answer_form", "grade_status", "grade_source", "is_unknown"},
            )
            summary_txt = (self.root / "regrade_ok" / "spotcheck_regrade_summary.json").read_text(encoding="utf-8")
            self.assertNotIn("SENTINEL", summary_txt)

            # Case 2: only 3 of 5 agree -> 23 + 3 = 26/28 (< 27) -> STOP (rc=2)
            async def fake_llm_3of5(messages):
                user_msg = messages[1]["content"]
                verdict = False if ("SENTINEL_REGRADE_Q_3" in user_msg or "SENTINEL_REGRADE_Q_4" in user_msg) else True
                return json.dumps({"correct": verdict}), "stop"

            sum_stop, rc_stop = srh.run_regrade(
                prior_summary_path=prior_sum_path,
                export_paths=[export_path],
                judge_base="http://127.0.0.1:9002/v1",
                judge_model="judge-local",
                out_dir=self.root / "regrade_stop",
                hybrid_grader_path=hg_path,
                solver_fn=fake_solve_5,
                llm_caller=fake_llm_3of5,
                rule_grader=lambda sol, ref: {"acc": 0.0, "incorrect_format": 0},
            )
            self.assertEqual(rc_stop, 2)
            self.assertFalse(sum_stop["passed"])
            self.assertEqual(sum_stop["combined_hybrid_match"], 26)

if __name__ == "__main__":
    unittest.main()
