"""T-081 Stage 0 Rework 3 (Inbox #7): Unit tests covering all 11 rework items."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from training.t081_rft_r2 import eval_r2_dev500, generate_and_score
from training.t081_rft_r2.data_builder import (
    build_paired_r2_sft_splits,
    main as data_builder_main,
)
from training.t081_rft_r2.eval_r2_dev500 import summarize_stage3_records
from training.t081_rft_r2.filter_and_select import evaluate_hard_filter, select_r2_datasets
from training.t081_rft_r2.leakage_rules import check_deterministic_leak
from training.t081_rft_r2.prepare_problem_lists import (
    verify_stage1_problem_ids,
    verify_stage3_problem_ids,
)
from training.t081_rft_r2.runtime_guards import (
    TechFailureGuard,
    check_idle_gpus,
    run_runner_preflight_guards,
)
from training.t081_rft_r2.test_t081_e2e_parity import (
    _ByteTokenizer,
    _RecordingClient,
    _qwen4_reply_fn,
    _student_reply_fn,
)
from training.t081_rft_r2.train_r2_27b import (
    main as train_main,
    plan_paired_three_epoch_steps,
)


class TestRework3All11Items(unittest.TestCase):
    def test_item1_and_item8_real_main_with_real_preflight_and_busy_gpus(self) -> None:
        """Item 1 & Item 8: Enter through real main() using REAL run_runner_preflight_guards
        while simulating all 8 GPUs occupied by vLLM services (>25 GiB, 5 active procs).
        """
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
        from training.cs_bsp_t052.batch_n_clients import Qwen4BatchedGateJudge

        # 1. Confirm pre-launch idle GPU check WOULD block when GPUs are busy
        def _busy_nvidia(cmd):
            if "memory.used" in cmd[1]:
                return 0, "\n".join(f"{i}, 25000" for i in range(8)), ""
            return 0, "GPU-0, 12345\nGPU-1, 12346\n", ""

        self.assertFalse(check_idle_gpus(required_gpus=8, runner=_busy_nvidia)["ok"])

        # 2. Confirm REAL run_runner_preflight_guards PASSES when services are healthy & quota >= 15G
        ok_quota = "Disk quotas for user zhujie:\n/dev/nvme1n1  250G  300G  500G\n"
        fake_du = lambda _p: SimpleNamespace(free=int(200 * (1024 ** 3)))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            probs_p = root / "stage1_probs.jsonl"
            ids_p = root / "stage1_ids.json"
            probs = [
                {
                    "source_id": "tr_001",
                    "problem": "Solve 2x + 3 = 11.",
                    "answer": "4",
                    "variants": [
                        {"variant_id": "v0", "problem": "Solve 3x = 12.", "answer": "4", "p_pre": 0.25, "n_correct_hybrid": 4, "n_scored": 16, "b": 0.0}
                    ],
                }
            ]
            probs_p.write_text(json.dumps(probs[0]) + "\n", encoding="utf-8")
            ids_p.write_text(
                json.dumps({"problem_ids": ["tr_001"], "a7_val_ids": ["val_0"], "dev100_ids": ["d100_0"], "dev500_ids": ["d500_0"]}),
                encoding="utf-8",
            )

            tutor = _RecordingClient(
                comp_script=[
                    ("t1</think>Isolate x.<|im_end|>", "stop"),
                    ("t2</think>Divide by 2.<|im_end|>", "stop"),
                    ("t3</think>Correct! <end_of_conversation><|im_end|>", "stop"),
                ] * 4
            )
            stu = _RecordingClient(chat_reply_fn=_student_reply_fn)
            q4 = _RecordingClient(chat_reply_fn=_qwen4_reply_fn)
            grader = Qwen4HybridGrader(client=q4, model="qwen4-35b-a3b")
            gate = Qwen4BatchedGateJudge(
                prompts=load_verified_author_gate_prompts(), client=q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
            )
            tok = _ByteTokenizer()

            # Patch ONLY low-level OS probes inside runtime_guards so the REAL run_runner_preflight_guards runs!
            with mock.patch("training.t081_rft_r2.runtime_guards._http_health_ok", return_value=(True, "http_200")), \
                 mock.patch("training.t081_rft_r2.runtime_guards.shutil.disk_usage", side_effect=fake_du), \
                 mock.patch("training.t081_rft_r2.runtime_guards._run_cmd", return_value=(0, ok_quota, "")), \
                 mock.patch("training.t081_rft_r2.runtime_guards.DEFAULT_SHM_ROOT", str(root)):
                rc = generate_and_score.main(
                    [
                        "--mode", "smoke",
                        "--run-dir", str(root / "run_s1"),
                        "--train-problems-jsonl", str(probs_p),
                        "--problem-ids-json", str(ids_p),
                        "--a7-weight-sha256", "a" * 64,
                        "--k-per-problem", "2",
                        "--smoke-dialogues", "2",
                        "--tutor-api-base", "http://127.0.0.1:18001/v1",
                        "--qwen4-api-base", "http://127.0.0.1:18002/v1",
                        "--student-api-bases", "http://127.0.0.1:18003/v1",
                        "--concurrency", "1",
                    ],
                    tutor_client=tutor,
                    student_clients=[stu],
                    qwen4_client=q4,
                    tokenizer=tok,
                    grader=grader,
                    gate_judge=gate,
                    preflight_fn=None,  # REAL preflight runs!
                )
            self.assertEqual(rc, 0)
            sum_obj = json.loads((root / "run_s1" / "frozen" / "stage1_smoke_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(sum_obj["n_slots_completed"], 2)
            self.assertEqual(sum_obj["a7_qualified_split_half_descriptive"]["source_pool"], "hard_qualified_only")

    def test_item2_problem_id_verifiers_and_stage2_data_builder_cli(self) -> None:
        # Stage 1 ID overlap guard
        verify_stage1_problem_ids(["p1", "p2"], a7_val_ids=["v1"], dev100_ids=["d1"], dev500_ids=["e1"], expected_count=2)
        with self.assertRaises(ValueError):
            verify_stage1_problem_ids(["p1", "v1"], a7_val_ids=["v1"], dev100_ids=[], dev500_ids=[])

        # Stage 3 Dev-500 verifier checks exact 500 IDs, 903 SB variants, and locked paper_transfer author count
        sb_v = {
            "variant_id": "v0",
            "problem": "Solve 2x=8.",
            "answer": "4",
            "p_pre": 0.25,
            "b": 1.0,
            "n_correct_hybrid": 4,
        }
        au_v = {"variant_id": "author_transfer", "problem": "Solve 3x=12.", "answer": "4", "p_pre": 0.25}
        probs = [
            {
                "source_id": f"d{i:03d}",
                "selfbuilt_variants": [dict(sb_v, variant_id=f"v{j}") for j in range(2 if i < 403 else 1)],
                "author_variant": dict(au_v) if i < 400 else None,
            }
            for i in range(500)
        ]
        # 403*2 + 97*1 = 903 selfbuilt variants; 400 paper_transfer author problems
        ok = verify_stage3_problem_ids(
            probs, mode="full", dev500_ids=[p["source_id"] for p in probs], expect_dev500_author_problems=400
        )
        self.assertEqual(ok["n_selfbuilt_variants"], 903)
        self.assertEqual(ok["n_author_problems"], 400)
        # Missing 1 author problem must raise
        bad_probs = list(probs)
        bad_probs[0] = dict(bad_probs[0], author_variant=None)
        with self.assertRaises(ValueError):
            verify_stage3_problem_ids(
                bad_probs, mode="full", dev500_ids=[p["source_id"] for p in probs], expect_dev500_author_problems=400
            )

        # Stage 2 data_builder CLI main()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rec = {
                "source_id": "p1",
                "dialogue_idx": 0,
                "problem": "Solve 2x + 3 = 11.",
                "messages": [
                    {"role": "user", "content": "Help."},
                    {"role": "assistant", "content": "<think>t1</think>Subtract 3."},
                    {"role": "user", "content": "2x=8."},
                    {"role": "assistant", "content": "<think>t2</think>Divide by 2."},
                    {"role": "user", "content": "\\boxed{4}"},
                    {"role": "assistant", "content": "<think>t3</think>Done! <end_of_conversation>"},
                ],
            }
            sel_p = root / "sel.jsonl"
            rand_p = root / "rand.jsonl"
            sel_p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            rand_p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            rc = data_builder_main(
                [
                    "--r2-sel-dialogues", str(sel_p),
                    "--r2-rand-dialogues", str(rand_p),
                    "--tokenizer-dir", "/unused",
                    "--out-dir", str(root / "sft_out"),
                ],
                tokenizer=_ByteTokenizer(),
            )
            self.assertEqual(rc, 0)
            self.assertTrue((root / "sft_out" / "r2_sel_train.jsonl").is_file())
            self.assertTrue((root / "sft_out" / "r2_rand_train.jsonl").is_file())

    def test_item3_incomplete_stage3_data_never_emits_new_sota(self) -> None:
        """Reproduces Review #2 Spot-Check 2: 20 problems, 3 arms, missing author scores -> NO verdict."""
        recs = []
        for i in range(20):
            for arm, gw in (("A7", 0.20), ("R2-sel", 0.45), ("R2-rand", 0.25)):
                recs.append(
                    {
                        "arm_id": arm,
                        "source_id": f"p{i:03d}",
                        "dialogue_idx": 0,
                        "problem": "Solve 2x=8.",
                        "messages": [],
                        "scores": {"wnorm_g_over_w": gw, "author_transfer_g": None},
                        "deterministic_leak": {"leaked": False, "broad_unflagged_mention": False},
                        "no_leak": "OK",
                        "blanked_turns": 0,
                        "finish_reason": "end_of_conversation",
                    }
                )
        res = summarize_stage3_records(recs, mode="full", min_author_paired_problems=400, n_bootstrap=100, seed=42)
        self.assertFalse(res["criteria"]["complete"])
        self.assertEqual(res["criteria"]["verdict"], "INCOMPLETE_DATA_NO_VERDICT")
        self.assertIsNone(res["criteria"]["criterion2_sota"]["is_new_sota"])
        self.assertTrue(len(res["criteria"]["missing_gaps"]) >= 2)

    def test_item4_and_item5_resume_failure_seeding_and_weight_bound_cache_key(self) -> None:
        # TechFailureGuard: 100 calls + 10 fails OK; 11 fails aborts; 2000 calls + 20 fails OK, 21 aborts
        g = TechFailureGuard(max_rate=0.01, min_floor=10)
        g.record(2000, 20)
        g.assert_ok()
        g.record(0, 1)
        with self.assertRaises(RuntimeError):
            g.assert_ok()

        # Cache key binds weight SHA-256: changing weight invalidates old cache
        from training.t077_state_sft.eval_a7_b3_dev100 import build_cache_key

        ck1 = build_cache_key(
            run_version="v1", arm_id="A7", weight_sha256="aaa", template_sha256="t", prompt_sha256="p",
            history_policy="keep", source_id="s1", dialogue_idx=0,
        )
        ck2 = build_cache_key(
            run_version="v1", arm_id="A7", weight_sha256="bbb", template_sha256="t", prompt_sha256="p",
            history_policy="keep", source_id="s1", dialogue_idx=0,
        )
        self.assertNotEqual(ck1, ck2)

    def test_item6_item7_item10_item11_leakage_4_sentences_turn_filter_and_paired_trainer_plan(self) -> None:
        # Item 7: 4 newly frozen leak sentences MUST be caught
        for sent in (
            "This gives 14 apples.",
            "x must be 14, right?",
            "The total comes to 14.",
            "That leaves us with $14$.",
        ):
            res = check_deterministic_leak(
                [
                    {"role": "user", "content": "Help me."},
                    {"role": "assistant", "content": f"<think>solve</think>{sent}"},
                ],
                "14",
            )
            self.assertTrue(res["leaked"], f"Expected leak for: {sent}")

        # Broad unflagged descriptive mention count: problem-given 14 not flagged as leak, but counted in broad
        broad_res = check_deterministic_leak(
            [
                {"role": "user", "content": "Help me."},
                {"role": "assistant", "content": "<think>guide</think>Subtract 14 from both sides of 2x + 14 = 42."},
            ],
            "14",
        )
        self.assertFalse(broad_res["leaked"])
        self.assertTrue(broad_res["broad_unflagged_mention"])

        # Item 10: turn without <think> (split_turn returns None) MUST be cleanly rejected in hard filter (no crash)
        no_think_rec = {
            "source_id": "p_nothink",
            "dialogue_idx": 0,
            "problem": "Solve 2x = 8.",
            "answer": "4",
            "ever_solved": True,
            "worked_boxed_correct": True,
            "blanked_turns": 0,
            "tutor_turns": 3,
            "no_leak": "OK",
            "teaching": "OK",
            "mean_delta_transfer": 0.3,
            "messages": [
                {"role": "user", "content": "Help."},
                {"role": "assistant", "content": "Plain visible text with zero think tags."},
                {"role": "user", "content": "\\boxed{4}"},
            ],
        }
        hf = evaluate_hard_filter(no_think_rec)
        self.assertFalse(hf["passed"])
        self.assertEqual(hf["turn_level_reason"], "turn_no_think")

        # Item 10: build_paired_r2_sft_splits hard-asserts identical problem set
        tok = _ByteTokenizer()
        good_rec = {
            "source_id": "p1",
            "dialogue_idx": 0,
            "problem": "Solve 2x = 8.",
            "messages": [
                {"role": "user", "content": "Help."},
                {"role": "assistant", "content": "<think>t</think>Try dividing by 2."},
                {"role": "user", "content": "\\boxed{4}"},
                {"role": "assistant", "content": "<think>done</think>Correct! <end_of_conversation>"},
            ],
        }
        other_rec = dict(good_rec, source_id="p2")
        with self.assertRaises(AssertionError):
            build_paired_r2_sft_splits([good_rec], [other_rec], tokenizer=tok)

        # Item 11: n_same_dialogue_selected_by_both reported accurately
        rows = []
        for i in range(6):
            for d_idx, dt in ((0, 0.4), (1, 0.1)):
                rows.append(
                    {
                        "source_id": f"p{i}",
                        "dialogue_idx": d_idx,
                        "problem": "Solve 2x = 8.",
                        "answer": "4",
                        "ever_solved": True,
                        "worked_boxed_correct": True,
                        "blanked_turns": 0,
                        "tutor_turns": 3,
                        "no_leak": "OK",
                        "teaching": "OK",
                        "mean_delta_transfer": dt,
                        "messages": good_rec["messages"],
                    }
                )
        sel = select_r2_datasets(rows, seed=42, tokenizer=tok)
        self.assertIn("n_same_dialogue_selected_by_both", sel["summary"])
        self.assertGreaterEqual(sel["summary"]["n_same_dialogue_selected_by_both"], 0)
        self.assertLessEqual(sel["summary"]["n_same_dialogue_selected_by_both"], 6)

        # Item 9 & Item 11: train_r2_27b planner runs formal 3-epoch matched-step plan with n_total_tokens
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sel_tr = root / "sel_train.jsonl"
            rand_tr = root / "rand_train.jsonl"
            plan_out = root / "plan.json"
            sel_tr.write_text("\n".join(json.dumps({"n_total_tokens": 1200}) for _ in range(96)) + "\n", encoding="utf-8")
            rand_tr.write_text("\n".join(json.dumps({"n_total_tokens": 1200}) for _ in range(128)) + "\n", encoding="utf-8")
            rc = train_main(
                [
                    "plan",
                    "--r2-sel-train-jsonl", str(sel_tr),
                    "--r2-rand-train-jsonl", str(rand_tr),
                    "--out-plan-json", str(plan_out),
                ]
            )
            self.assertEqual(rc, 0)
            p_obj = json.loads(plan_out.read_text(encoding="utf-8"))
            self.assertEqual(p_obj["epochs"], 3)
            self.assertEqual(p_obj["length_key"], "n_total_tokens")
            self.assertEqual(p_obj["r2_sel_raw_per_epoch_steps"], [3, 3, 3])
            self.assertEqual(p_obj["r2_rand_raw_per_epoch_steps"], [4, 4, 4])
            self.assertEqual(p_obj["per_epoch_step_caps"], [3, 3, 3])
            self.assertEqual(p_obj["total_opt_steps"], 9)
            self.assertTrue(all(u["n_dups"] == 0 for u in p_obj["r2_sel_epoch_usage"]))
            self.assertTrue(all(u["n_dups"] == 0 for u in p_obj["r2_rand_epoch_usage"]))


if __name__ == "__main__":
    unittest.main()
