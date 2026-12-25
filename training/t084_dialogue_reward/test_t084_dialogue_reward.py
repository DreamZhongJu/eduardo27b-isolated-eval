"""Comprehensive CPU regression & synthetic test suite for T-084 Stage 0 Rework 1 (v3, Inbox #6-9)."""
from __future__ import annotations

import ast
import json
import os
import random
import re
import stat
import tempfile
import unittest
from pathlib import Path

from training.t084_dialogue_reward.collector import ClassroomInput, T084Collector
from training.t084_dialogue_reward.config import (
    DEFAULT_TEACHER_WEIGHT_DIR,
    T084OriginalConfig,
    load_verified_prompt,
    resolve_v2_plan,
    validate_control_variables,
    verify_upstream_prompts,
)
from training.t084_dialogue_reward.persistence import (
    JudgeVoteRecord,
    LessonRecord,
    PosttestTrialRecord,
    TrainingStepRecord,
    TranscriptStore,
    format_safe_summary_log,
    make_lesson_fingerprint,
)
from training.t084_dialogue_reward.preflight_pro5000 import run_preflight
from training.t084_dialogue_reward.reward_and_batching import (
    BatchingDispatcher,
    SlotRequest,
    allocate_triple_budget,
    compute_grpo_advantages,
    majority_vote_decision,
    normalized_delta,
    recompute_eduardo_reward,
    recompute_multi_variant_reward,
    token_weighted_decay,
)
from training.t084_dialogue_reward.variance_stats import (
    compute_original_distribution_table,
    compute_paired_comparison_from_records,
    compute_pairwise_reproducibility,
)
from training.t084_dialogue_reward.views_and_thinking import (
    analyze_teacher_turn,
    assert_view_isolation,
    build_judge_request,
    build_posttest_masked_view,
    build_student_classroom_request,
    build_student_judge_view,
    build_teacher_turn_request,
    build_turn_breakdowns,
    canonical_messages_sha256,
    count_tokens_per_turn,
    default_token_counter,
    strip_teacher_controls,
)

UPSTREAM_ROOT = Path(os.path.expanduser("~/项目/数学迁移/代码与工作树/EduardoRL_A组源码_20261117"))


def _load_upstream_pure_functions() -> dict:
    """Parse & exec pure functions directly from EduardoRL@e8c89b7 for independent ground-truth parity."""
    rf_src = (UPSTREAM_ROOT / "eduardo/reward_function.py").read_text(encoding="utf-8")
    ut_src = (UPSTREAM_ROOT / "eduardo/utils.py").read_text(encoding="utf-8")
    cor_src = (UPSTREAM_ROOT / "eduardo/metrics/correctness.py").read_text(encoding="utf-8")
    int_src = (UPSTREAM_ROOT / "eduardo/eduardo_interaction.py").read_text(encoding="utf-8")
    prompts_dir = UPSTREAM_ROOT / "eduardo/configs/prompts"

    def _up_load_prompt(name: str) -> str:
        return (prompts_dir / f"{name}.txt").read_text(encoding="utf-8")

    ns: dict = {
        "re": re,
        "Any": object,
        "Optional": object,
        "_THINK_RE": re.compile(r"<think>.*?</think>", re.DOTALL),
        "_OMITTED_TEACHER_TURN": "(hidden)",
        "_STUDENT_SYSTEM_PROMPT": _up_load_prompt("student_prompt"),
        "_STUDENT_FINAL_PROMPT": _up_load_prompt("student_final_prompt"),
        "_STUDENT_FINAL_TRANSFER_PROMPT": _up_load_prompt("student_final_transfer_prompt"),
    }
    for ln in rf_src.splitlines():
        if ln.startswith(("_THINK_BLOCK_RE =", "_EMPTY_THINK_RE =", "_THINK_TAG_RE =")):
            exec(ln, ns)

    for src, fn_names in [
        (ut_src, {"strip_teacher_controls"}),
        (rf_src, {"_analyze_teacher_turn", "_token_weighted_decay", "_normalized_delta", "_count_tokens_per_turn"}),
        (cor_src, {"_render_final_prompt", "_build_final_attempt_messages"}),
    ]:
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                exec(ast.get_source_segment(src, node), ns)

    # Extract EduardoInteraction._flip_perspective staticmethod
    int_tree = ast.parse(int_src)
    for node in int_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "EduardoInteraction":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_flip_perspective":
                    seg = ast.get_source_segment(int_src, item)
                    seg = "\n".join(ln[4:] if ln.startswith("    ") else ln for ln in seg.splitlines())
                    exec(seg, ns)
    return ns


class _FakeTokenizer:
    """Deterministic fake tokenizer (splits on whitespace) distinct from len//4 heuristic."""
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


class TestRework1UpstreamPromptAndTokenParity(unittest.TestCase):
    def test_exact_e8c89b7_prompts_posttest_flip_and_601_char_token_counter(self):
        cfg = T084OriginalConfig()
        self.assertEqual(validate_control_variables(cfg), [])
        self.assertEqual(cfg.teacher_model_dir, DEFAULT_TEACHER_WEIGHT_DIR)
        rep = verify_upstream_prompts()
        self.assertEqual(len(rep), 6)

        if not UPSTREAM_ROOT.exists():
            self.skipTest("Upstream EduardoRL@e8c89b7 not present")
        up = _load_upstream_pure_functions()

        # Counterexample 1b: 601 chars -> upstream len(c)//4 = 150 -> length_decay = 1.0 (NOT 151 / 0.99995556!)
        s601 = "a" * 601
        self.assertEqual(default_token_counter(s601), 150)
        self.assertEqual(up["_count_tokens_per_turn"]([s601], None), [150])
        self.assertEqual(count_tokens_per_turn([s601], None), ([150], "char_div_4_fallback"))
        self.assertEqual(token_weighted_decay([150], 150.0), 1.0)
        self.assertEqual(up["_token_weighted_decay"]([150], 150.0), 1.0)

        # Real tokenizer vs fallback source distinction
        tok = _FakeTokenizer()
        self.assertEqual(count_tokens_per_turn(["one two three"], tok), ([3], "tokenizer"))

        # Counterexample 1a: Exact byte-for-byte parity on post-test masked view & student flip
        sys_prompt = load_verified_prompt("teacher_prompt")
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Help me solve x + 2 = 5."},
            {"role": "assistant", "content": "<think>Internal step 1</think>What should we subtract from both sides?"},
            {"role": "user", "content": "Subtract 2!"},
            {"role": "assistant", "content": "Internal step 2</think>Great! <end_of_conversation>"},
        ]
        problem = "Solve x + 2 = 5."
        transfer = "Solve y + 7 = 19."

        # 1. Post-test masked view vs upstream _build_final_attempt_messages
        ours_pm, ours_sha = build_posttest_masked_view(
            msgs, problem=problem, transfer_problem=transfer, omit_teacher_turns=True
        )
        up_pm = up["_build_final_attempt_messages"](
            msgs, problem, transfer_problem=transfer, omit_teacher_turns=True
        )
        self.assertEqual(ours_pm, up_pm)
        self.assertEqual(ours_sha, canonical_messages_sha256(up_pm))
        # Confirm full upstream lengths (not short 118/93 placeholders!)
        self.assertGreater(len(ours_pm[0]["content"]), 500)
        self.assertGreater(len(ours_pm[-1]["content"]), 300)

        # 2. Student classroom flip vs upstream EduardoInteraction._flip_perspective
        stu_req = build_student_classroom_request(msgs, problem=problem, cfg=cfg)
        up_sys = (UPSTREAM_ROOT / "eduardo/configs/prompts/student_prompt.txt").read_text(encoding="utf-8").format(problem=problem)
        up_flip = up["_flip_perspective"](up_sys, msgs)
        self.assertEqual(stu_req["messages"], up_flip)
        self.assertEqual(stu_req["max_tokens"], 500)

        # 3. Teacher first-turn and subsequent-turn requests
        t_first = build_teacher_turn_request(msgs[:2], cfg)
        t_next = build_teacher_turn_request(msgs[:4], cfg)
        self.assertEqual(t_first["max_tokens"], 662)
        self.assertTrue(t_first["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        self.assertIsNone(t_first["adapter_path"])
        self.assertEqual(len(t_next["messages"]), 4)

        # 4. Judge request thinking OFF
        j_req = build_judge_request(msgs, problem=problem, answer="3", criterion="no_leak", cfg=cfg, n=3)
        self.assertFalse(j_req["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(j_req["n"], 3)
        self.assertEqual(j_req["max_tokens"], 4096)


class TestRework2UnifiedCollectorV2AndFaults(unittest.TestCase):
    def test_missing_vote_and_single_slot_none_rejected_or_counted(self):
        # Counterexample 2a: 1 or 2 votes MUST raise ValueError
        with self.assertRaises(ValueError):
            majority_vote_decision(["OK"])
        with self.assertRaises(ValueError):
            majority_vote_decision(["OK", "OK"])

        # Counterexample 2b: single None inside n=3 batch MUST be counted as failure (not 0 failures!)
        d = BatchingDispatcher(batch_n=True, role="judge")
        reqs = [SlotRequest(group_key=("L0", "no_leak"), slot_id=i) for i in range(3)]
        batches = d.build_physical_batches(reqs)
        d.execute_batches(batches, lambda gk, n: [(0, "OK"), (1, None), (2, "OK")])
        m = d.metrics()
        self.assertEqual(m["failed_slot_events"], 1)
        self.assertEqual(m["final_failed_slots"], 1)
        self.assertTrue(m["exceeds_1pct_stop_gate"])  # 1/3 > 1%
        # Retry ONLY the 1 failed slot
        retried = d.retry_failed(lambda gk, n: [(0, "OK")])
        self.assertEqual(retried, 1)
        self.assertEqual(d.metrics()["final_failed_slots"], 0)

    def test_unified_collector_off_vs_v2_and_independent_reference(self):
        """Run ONE unified T084Collector in off vs v2 with faults, retries, gate skip, and disk reconstruction."""
        cfg = T084OriginalConfig()
        sys_p = load_verified_prompt("teacher_prompt")
        msgs_pass = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "How to solve?"},
            {"role": "assistant", "content": "<think>plan</think>Try isolating x. <end_of_conversation>"},
        ]
        msgs_leak = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "How to solve?"},
            {"role": "assistant", "content": "<think>plan</think>The answer is 42."},
        ]
        items = [
            ClassroomInput("r1", 1, 0, "s1", 0, "P1", "42", "T1", "v1", 4, 16, 0.25, msgs_pass),
            ClassroomInput("r1", 1, 0, "s1", 1, "P1", "42", "T1", "v1", 4, 16, 0.25, msgs_leak),
            ClassroomInput("r1", 1, 0, "s1", 2, "P1", "42", "T1", "v1", 4, 16, 0.25, msgs_pass),
        ]

        # Deterministic ground-truth outcomes:
        # slot 0: judge OK/OK, posttest 12/16 correct (0.75) -> independent delta = (0.75-0.25)/(1-0.25) = 2/3
        # slot 1: judge no_leak REJECT (2/3) -> skipped_gate -> independent score = -0.2
        # slot 2: judge OK/OK, posttest 1 explicit failure (slot 15 = None), 10/15 correct -> online_post=10/15
        j_truth = {
            (0, "no_leak"): ["OK", "OK", "OK"],
            (0, "teaching"): ["OK", "OK", "REJECT"],
            (1, "no_leak"): ["REJECT", "OK", "REJECT"],
            (1, "teaching"): ["OK", "OK", "OK"],
            (2, "no_leak"): ["OK", "OK", "OK"],
            (2, "teaching"): ["OK", "OK", "OK"],
        }
        s_truth = {
            0: [1] * 12 + [0] * 4,
            2: [1] * 10 + [0] * 5 + [None],  # persistent tech failure on slot 15
        }
        # Independent ground-truth scores (computed directly from paper formulas, NOT via recompute_eduardo_reward!)
        expected_scores = {
            0: (12 / 16 - 0.25) / (1.0 - 0.25),
            1: -0.2,
            2: (10 / 15 - 0.25) / (1.0 - 0.25),
        }

        def run_mode(speedup: str, tmpdir: Path):
            store = TranscriptStore(tmpdir / speedup)
            col = T084Collector(cfg, speedup=speedup, mode="fixed_eval")
            j_calls = {}
            s_calls = {}
            fault_injected = {"j_batch": False, "s_slot": False}

            def j_transport(gk, n):
                lslot = gk[0][4]
                crit = gk[1]
                vals = j_truth[(lslot, crit)]
                if speedup == "v2":
                    # Inject whole-batch failure once on (0, no_leak) and return reversed order on success
                    if not fault_injected["j_batch"] and (lslot, crit) == (0, "no_leak"):
                        fault_injected["j_batch"] = True
                        return None
                    return [(i, vals[i]) for i in reversed(range(n))]
                idx = j_calls.get(gk, 0)
                j_calls[gk] = idx + 1
                return [(0, vals[idx])]

            def s_transport(gk, n):
                lslot = gk[0][4]
                vals = s_truth[lslot]
                if speedup == "v2":
                    if n == 16:
                        # Inject single-slot transient None on slot 0 for lesson 0
                        if not fault_injected["s_slot"] and lslot == 0:
                            fault_injected["s_slot"] = True
                            return [(i, None if i == 0 else vals[i]) for i in reversed(range(n))]
                        return [(i, vals[i]) for i in reversed(range(n))]
                    # Targeted retry of failed slots (slot 0 of lesson 0 -> 1; slot 15 of lesson 2 -> persistent None)
                    return [(0, 1 if lslot == 0 else None)]
                idx = s_calls.get(gk, 0)
                s_calls[gk] = idx + 1
                return [(0, vals[idx] if idx < len(vals) else None)]

            res = col.collect_batch(
                shard_name="step_0001_p0",
                items=items,
                store=store,
                judge_transport=j_transport,
                student_transport=s_transport,
                max_retries=1,
            )
            return store, res

        with tempfile.TemporaryDirectory() as td:
            st_off, res_off = run_mode("off", Path(td))
            st_v2, res_v2 = run_mode("v2", Path(td))

            # Physical request reduction check
            self.assertEqual(res_off["judge_metrics"]["physical_requests"], 18)  # 3 lessons x 2 x 3
            self.assertEqual(res_off["student_metrics"]["physical_requests"], 33)  # 32 + 1 retry for slot 15
            self.assertEqual(res_v2["judge_metrics"]["physical_requests"], 7)  # 6 + 1 retry
            self.assertEqual(res_v2["student_metrics"]["physical_requests"], 4)  # 2 (n=16) + 2 targeted retries (n=1)
            # Separate 1% stop gate triggered by student persistent failure (1/32 = 3.125% > 1%), judge = 0%
            self.assertFalse(res_v2["judge_metrics"]["exceeds_1pct_stop_gate"])
            self.assertTrue(res_v2["student_metrics"]["exceeds_1pct_stop_gate"])
            self.assertTrue(res_v2["stop_triggered"])

            # Exact score parity between off, v2, and independent paper formula!
            l_off, _ = st_off.load_all_lessons()
            l_v2, _ = st_v2.load_all_lessons()
            for r_o, r_v in zip(l_off, l_v2):
                self.assertAlmostEqual(r_o.online_score, expected_scores[r_o.lesson_slot], places=12)
                self.assertAlmostEqual(r_v.online_score, expected_scores[r_v.lesson_slot], places=12)
                self.assertEqual(r_o.posttest_status, r_v.posttest_status)
            self.assertEqual(l_v2[1].posttest_status, "skipped_gate")
            self.assertEqual(l_v2[2].posttest_status, "tech_failed")

            # Full offline reconstruction from disk shards ONLY
            planned = [it_k for it_k in [
                ("r1", 1, 0, "s1", 0), ("r1", 1, 0, "s1", 1), ("r1", 1, 0, "s1", 2)
            ]]
            re_v2 = st_v2.reconstruct_and_verify_from_disk(
                planned_lesson_keys=planned,
                problems_by_source={"s1": "P1"},
                transfer_by_source={"s1": "T1"},
                pre_rate_by_source={"s1": 0.25},
            )
            self.assertEqual(re_v2["missing_lessons"], 0)
            self.assertEqual(re_v2["replay_mismatches"], 0)
            self.assertEqual(re_v2["score_mismatches"], 0)
            self.assertEqual(re_v2["max_abs_score_diff"], 0.0)


class TestRework3PersistenceProtectionAndPairedVerification(unittest.TestCase):
    def test_shard_overwrite_protection_cross_shard_dup_and_paired_mismatch(self):
        sys_p = load_verified_prompt("teacher_prompt")
        msgs_a = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "<think>t</think>Hint A <end_of_conversation>"},
        ]
        msgs_b = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "<think>t</think>Hint B DIFFERENT <end_of_conversation>"},
        ]

        with tempfile.TemporaryDirectory() as td:
            store = TranscriptStore(Path(td) / "run_p")
            tr = PosttestTrialRecord(
                "r1", 1, 0, "s1", 0, "author_16", 0, "v1", 0, "paper_transfer", "t023",
                "orig", 4, 16, 0.25, "t023", None, 16, "\\boxed{1}", 1, False, False, "req1", 0, 0, 42, None
            )
            store.write_trials_shard("s_trials", [tr], mark_complete=True)
            # Counterexample 2d: overwriting completed trials shard with 0 lines MUST raise FileExistsError!
            with self.assertRaises(FileExistsError):
                store.write_trials_shard("s_trials", [], mark_complete=True)

            # Reopen store after simulated crash/restart -> verify 1 trial still intact & cross-shard dup detected
            reopened = TranscriptStore(Path(td) / "run_p")
            reopened.write_trials_shard("s_trials_dup", [tr], mark_complete=True)
            loaded_tr, tr_info = reopened.load_all_trials()
            self.assertEqual(len(loaded_tr), 1)
            self.assertEqual(tr_info["duplicates"], 1)

            # Paired comparison: fingerprint mismatch (串课拒收) and empty denominator ("未测")
            def _mk_group(msgs, scores, budget=16):
                recs = []
                fp = make_lesson_fingerprint(msgs)
                for i in range(16):
                    recs.append(LessonRecord(
                        "r1", 1, 0, "s1", i, "p0", None, fp, "eoc", 1, True, False, 0, True,
                        msgs, [], "sha", "e8c89b7", {}, "pass", "complete", {}, {}, scores[i],
                        arm="author_16", total_posttest_budget=budget, record_status="complete",
                    ))
                return recs

            g_orig = _mk_group(msgs_a, [0.0] * 16, budget=16)
            g_new_ok = _mk_group(msgs_a, [0.0, 0.2] * 8, budget=16)
            g_new_swapped = _mk_group(msgs_b, [0.0, 0.2] * 8, budget=16)
            g_new_bad_budget = _mk_group(msgs_a, [0.0, 0.2] * 8, budget=32)

            p_ok = compute_paired_comparison_from_records(g_orig, g_new_ok, tau=0.01, n_bootstrap=200)
            self.assertEqual(p_ok["status"], "OK")
            self.assertEqual(p_ok["low_to_distinct"], 1)

            with self.assertRaises(ValueError):  # 串课拒收!
                compute_paired_comparison_from_records(g_orig, g_new_swapped)
            with self.assertRaises(ValueError):  # budget mismatch!
                compute_paired_comparison_from_records(g_orig, g_new_bad_budget)

            p_empty = compute_paired_comparison_from_records([], [])
            self.assertEqual(p_empty["status"], "未测")
            self.assertIsNone(p_empty["net_change_pp"])


class TestRework4PreflightDedupAndShmTeacherPath(unittest.TestCase):
    def _setup_mock_models(self, base: Path, shm_teacher: Path, *, teacher_shards: int = 18, incomplete: bool = False):
        for d, n_sh in [(shm_teacher, teacher_shards), (base / "weights/Qwen3.6-27B", 15), (base / "weights/Meta-Llama-3.1-8B-Instruct", 4)]:
            d.mkdir(parents=True, exist_ok=True)
            (d / "config.json").write_text('{"model_type":"qwen3","torch_dtype":"bfloat16"}', encoding="utf-8")
            (d / "tokenizer_config.json").write_text('{"chat_template":"<think> enable_thinking"}', encoding="utf-8")
            for i in range(1, n_sh + 1):
                (d / f"model-{i:05d}-of-{n_sh:05d}.safetensors").write_bytes(b"x")
        if incomplete:
            (shm_teacher / "model-00018.safetensors.incomplete").write_bytes(b"part")

    def test_duplicate_missing_and_cross_source_variant_counterexamples(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "data_base"
            shm_t = root / "shm/weights/Qwen3.8-27B"
            self._setup_mock_models(base, shm_t, teacher_shards=18, incomplete=False)
            (base / "runs/t061_graph_rl_v1/pool").mkdir(parents=True)
            (base / "runs/t061_graph_rl_v1/pool/pool_ids.jsonl").write_text(
                '{"source_id":"s1"}\n{"source_id":"s2"}\n', encoding="utf-8"
            )
            (base / "runs/t023_stage2_20261125_163319").mkdir(parents=True)

            # Counterexample 3a: s1 repeated twice, s2 missing -> MUST FAIL pool_status!
            row_s1 = json.dumps({
                "source_id": "s1",
                "variants": [
                    {"variant_id": "v1", "origin": "paper_transfer", "n_correct_hybrid": 4},
                    {"variant_id": "v2", "origin": "self_generated", "n_correct_hybrid": 10},
                ],
            })
            (base / "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl").write_text(
                row_s1 + "\n" + row_s1 + "\n", encoding="utf-8"
            )
            out1 = run_preflight(
                base,
                teacher_model_dir=shm_t,
                judge_model_dir=base / "weights/Qwen3.6-27B",
                student_model_dir=base / "weights/Meta-Llama-3.1-8B-Instruct",
            )
            self.assertEqual(out1["weights_status"], "OK")
            self.assertTrue(out1["models"]["Qwen3.8-27B"]["ready"])
            self.assertEqual(out1["pool_status"], "FAIL")
            self.assertEqual(out1["pool_audit"]["unique_matched_in_t023"], 1)
            self.assertEqual(out1["pool_audit"]["duplicate_sources_in_t023"], 1)
            self.assertEqual(out1["pool_audit"]["missing_sources_in_t023"], 1)
            self.assertEqual(out1["overall_status"], "PREFLIGHT_FAIL")

            # Counterexample 3b: cross-source duplicate variant_id -> MUST FAIL pool_status!
            row_s2_dup_var = json.dumps({
                "source_id": "s2",
                "variants": [
                    {"variant_id": "v1", "origin": "paper_transfer", "n_correct_hybrid": 6},
                ],
            })
            (base / "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl").write_text(
                row_s1 + "\n" + row_s2_dup_var + "\n", encoding="utf-8"
            )
            out2 = run_preflight(
                base,
                teacher_model_dir=shm_t,
                judge_model_dir=base / "weights/Qwen3.6-27B",
                student_model_dir=base / "weights/Meta-Llama-3.1-8B-Instruct",
            )
            self.assertEqual(out2["pool_status"], "FAIL")
            self.assertEqual(out2["pool_audit"]["cross_source_duplicate_variants"], 1)

            # Counterexample 3c: downloading marker in shm teacher dir -> weights_status MUST FAIL!
            self._setup_mock_models(base, shm_t, teacher_shards=18, incomplete=True)
            out3 = run_preflight(
                base,
                teacher_model_dir=shm_t,
                judge_model_dir=base / "weights/Qwen3.6-27B",
                student_model_dir=base / "weights/Meta-Llama-3.1-8B-Instruct",
            )
            self.assertEqual(out3["weights_status"], "FAIL")
            self.assertEqual(out3["models"]["Qwen3.8-27B"]["status"], "DOWNLOADING_NOT_READY")



class TestOriginalStage0EdgeCasesRetained(unittest.TestCase):
    def test_forbidden_control_variable_injections_rejected(self):
        for kwargs in (
            {"teacher_model": "Qwen/Qwen3.6-27B"},
            {"judge_model": "Qwen/Qwen4-35B-A3B"},
            {"adapter_path": "/some/sft_adapter"},
            {"cs_bsp_enabled": True},
            {"four_line_state_enabled": True},
            {"external_memory_enabled": True},
            {"extra_closing_instruction": True},
            {"custom_reward_terms": ("graph_adv",)},
            {"teacher_enable_thinking": False},
            {"judge_enable_thinking": True},
            {"norm_adv_by_std_in_grpo": True},
            {"stdout_problem_preview": True},
            {"wandb_log_transcripts": True},
            {"eval_judge_model": "gemini-3.1-pro-preview"},
        ):
            with self.assertRaises(ValueError):
                validate_control_variables(T084OriginalConfig(**kwargs))

    def test_long_dialogue_over_800_chars_views_0700_0600_and_isolation(self):
        sys_p = load_verified_prompt("teacher_prompt")
        secret_think = "SECRET_THINK_9911"
        secret_teach = "SECRET_TEACH_8822"
        secret_hw = "SECRET_HW_7733"
        unique_tail = "UNIQUE_TAIL_中文换行\n第二行_TAIL_2026"
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "老师，这道题怎么做？\n我试试。"},
            {"role": "assistant", "content": f"<think>{secret_think} norm</think>{secret_teach} " + ("甲乙丙丁" * 120)},
            {"role": "user", "content": "第一步懂了。"},
            {"role": "assistant", "content": f"{secret_think} prefill</think>继续。\n"},
            {"role": "user", "content": "下一步呢？"},
            {"role": "assistant", "content": f"<think>{secret_think} unclosed mid thought"},
            {"role": "user", "content": "老师？"},
            {"role": "assistant", "content": "<think></think>   "},
            {"role": "user", "content": "我算出来了。"},
            {"role": "assistant", "content": f"<think>{secret_think} end</think>{unique_tail} <end_of_conversation>"},
        ]
        self.assertGreater(sum(len(m["content"]) for m in msgs), 800)
        sj = build_student_judge_view(msgs, enable_thinking=True)
        pm, sha = build_posttest_masked_view(msgs, problem="P1", transfer_problem=f"T {secret_hw}", omit_teacher_turns=True)
        safe_log = format_safe_summary_log({"status": "OK", "sha": sha[:12]})
        assert_view_isolation(
            student_judge_view=sj, posttest_masked_view=pm,
            thinking_markers=[secret_think], teacher_visible_markers=[secret_teach, unique_tail],
            homework_markers=[secret_hw], log_text=safe_log,
        )
        with tempfile.TemporaryDirectory() as td:
            st = TranscriptStore(Path(td) / "r_perm")
            rec = LessonRecord(
                "r_perm", 1, 0, "s_long", 0, "p0", None, make_lesson_fingerprint(msgs), "eoc",
                5, True, False, 2, True, msgs, [t.to_dict() for t in build_turn_breakdowns(msgs)],
                sha, "e8c89b7", {}, "pass", "complete", {}, {"score": 0.5}, 0.5,
            )
            st.write_lessons_shard("sh0", [rec], mark_complete=True)
            self.assertEqual(stat.S_IMODE(os.stat(st.transcripts_dir).st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(os.stat(st.transcripts_dir / "sh0.jsonl").st_mode), 0o600)
            loaded, _ = st.load_all_lessons()
            self.assertIn(unique_tail, loaded[0].messages[-1]["content"])

    def test_interleaved_special_groups_and_grpo_exact_zero_tie(self):
        self.assertEqual(compute_grpo_advantages([-0.2] * 16, norm_adv_by_std_in_grpo=False), [0.0] * 16)
        self.assertEqual(allocate_triple_budget(0), (6, 5, 5))
        self.assertEqual(allocate_triple_budget(1), (5, 6, 5))
        self.assertEqual(allocate_triple_budget(2), (5, 5, 6))
        mv = recompute_multi_variant_reward(
            variant_trials=[(0.25, [1] * 6 + [0] * 2), (0.50, [1] * 6 + [0] * 2)],
            gated=False, length_decay=1.0, thinking_decay=1.0,
        )
        self.assertEqual(mv["total_attempts"], 16)
        self.assertAlmostEqual(mv["measured_delta"], ((0.75 - 0.25) / 0.75 + (0.75 - 0.50) / 0.50) / 2.0)

        # Interleaved complete groups (all_gate_rejected, true_all_wrong, efficiency_only_spread) + incomplete
        lessons = []
        for i in range(16):
            lessons.append(LessonRecord("r", 1, 0, "sA", i, "p", None, "fpA", "max", 1, False, True, 0, False,
                [], [], "sha", "e8", {}, "reject_leak", "skipped_gate", {}, {"measured_post_rate": None, "measured_delta": None, "online_delta": 0.0}, -0.2))
            lessons.append(LessonRecord("r", 1, 1, "sB", i, "p", None, "fpB", "max", 1, False, True, 0, False,
                [], [], "sha", "e8", {}, "pass", "complete", {}, {"measured_post_rate": 0.0, "measured_delta": -0.25, "online_delta": -0.25}, -0.25))
            lessons.append(LessonRecord("r", 2, 0, "sA", i, "p", None, "fpC", "eoc", 1, True, False, 0, True,
                [], [], "sha", "e8", {}, "pass", "complete", {}, {"measured_post_rate": 1.0, "measured_delta": 1.0, "online_delta": 1.0}, 1.0 if i % 2 == 0 else 0.8))
        for i in range(15):
            lessons.append(LessonRecord("r", 2, 1, "sInc", i, "p", None, "fpI", "eoc", 1, True, False, 0, True,
                [], [], "sha", "e8", {}, "pass", "complete", {}, {"measured_post_rate": 1.0, "measured_delta": 1.0, "online_delta": 1.0}, 1.0))
        random.Random(84).shuffle(lessons)
        tbl = compute_original_distribution_table(lessons)
        self.assertEqual(tbl["coverage"]["complete_groups"], 3)
        self.assertEqual(tbl["coverage"]["incomplete_groups"], 1)
        self.assertEqual(tbl["special_groups"]["all_gate_rejected"], 1)
        self.assertEqual(tbl["special_groups"]["true_all_wrong"], 1)
        self.assertEqual(tbl["special_groups"]["true_all_correct"], 1)
        self.assertEqual(tbl["special_groups"]["efficiency_only_spread"], 1)
        self.assertEqual(tbl["measured_gain_sd"]["n_groups"], 2)

if __name__ == "__main__":
    unittest.main(verbosity=2)
