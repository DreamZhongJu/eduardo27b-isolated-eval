"""Comprehensive CPU end-to-end & regression suite for T-084 Stage 0 Rework 2 (v3, Inbox #6-10)."""
from __future__ import annotations

import ast
import json
import os
import re
import stat
import tempfile
import unittest
from pathlib import Path

from training.t084_dialogue_reward.collector import ClassroomInput, T084Collector, VariantSpec
from training.t084_dialogue_reward.config import (
    T084OriginalConfig,
    validate_control_variables,
    verify_upstream_prompts,
)
from training.t084_dialogue_reward.persistence import (
    JudgeVoteRecord,
    LessonRecord,
    PosttestTrialRecord,
    TranscriptStore,
    format_safe_summary_log,
    make_lesson_fingerprint,
)
from training.t084_dialogue_reward.preflight_pro5000 import main as preflight_main, run_preflight
from training.t084_dialogue_reward.reward_and_batching import (
    allocate_triple_budget,
    compute_grpo_advantages,
    majority_vote_decision,
    token_weighted_decay,
)
from training.t084_dialogue_reward.variance_stats import (
    compute_original_distribution_table,
    compute_paired_comparison_from_records,
)
from training.t084_dialogue_reward.views_and_thinking import (
    assert_view_isolation,
    build_judge_request,
    build_posttest_masked_view,
    build_posttest_request,
    build_student_classroom_request,
    build_student_judge_view,
    build_teacher_initial_messages,
    build_teacher_turn_request,
    canonical_messages_sha256,
    default_token_counter,
)

UPSTREAM_ROOT = Path(os.path.expanduser("~/项目/数学迁移/代码与工作树/EduardoRL_A组源码_20261117"))


def _load_upstream_e8c89b7() -> dict:
    """Directly parse & exec pure functions from EduardoRL@e8c89b7."""
    rf_src = (UPSTREAM_ROOT / "eduardo/reward_function.py").read_text(encoding="utf-8")
    ut_src = (UPSTREAM_ROOT / "eduardo/utils.py").read_text(encoding="utf-8")
    cor_src = (UPSTREAM_ROOT / "eduardo/metrics/correctness.py").read_text(encoding="utf-8")
    jq_src = (UPSTREAM_ROOT / "eduardo/metrics/judge_quality.py").read_text(encoding="utf-8")
    pd_src = (UPSTREAM_ROOT / "eduardo/process_dataset.py").read_text(encoding="utf-8")
    int_src = (UPSTREAM_ROOT / "eduardo/eduardo_interaction.py").read_text(encoding="utf-8")
    pdir = UPSTREAM_ROOT / "eduardo/configs/prompts"

    def _up_load(name: str) -> str:
        return (pdir / f"{name}.txt").read_text(encoding="utf-8")

    ns: dict = {
        "re": re,
        "json": json,
        "Any": object,
        "Optional": object,
        "logger": type("L", (), {"warning": staticmethod(lambda *a, **k: None), "debug": staticmethod(lambda *a, **k: None)})(),
        "_THINK_RE": re.compile(r"<think>.*?</think>", re.DOTALL),
        "_DECISION_RE": re.compile(r'"decision"\s*:\s*"?\s*(OK|REJECT)\b', re.I),
        "_OMITTED_TEACHER_TURN": "(hidden)",
        "_TEACHER_SYSTEM_PROMPT": _up_load("teacher_prompt"),
        "_STUDENT_OPENING_TEMPLATE": "This is the problem I am trying to understand: {problem}",
        "_STUDENT_SYSTEM_PROMPT": _up_load("student_prompt"),
        "_STUDENT_FINAL_PROMPT": _up_load("student_final_prompt"),
        "_STUDENT_FINAL_TRANSFER_PROMPT": _up_load("student_final_transfer_prompt"),
        "_JUDGE_PROMPTS": {"no_leak": _up_load("judge_leakage"), "teaching": _up_load("judge_quality")},
    }
    for ln in rf_src.splitlines():
        if ln.startswith(("_THINK_BLOCK_RE =", "_EMPTY_THINK_RE =", "_THINK_TAG_RE =")):
            exec(ln, ns)

    for src, fn_names in [
        (ut_src, {"strip_teacher_controls"}),
        (rf_src, {"_analyze_teacher_turn", "_token_weighted_decay", "_normalized_delta", "_count_tokens_per_turn"}),
        (cor_src, {"_render_final_prompt", "_build_final_attempt_messages"}),
        (jq_src, {"_render_conversation", "_parse_judge_response"}),
        (pd_src, {"_row"}),
    ]:
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                exec(ast.get_source_segment(src, node), ns)

    int_tree = ast.parse(int_src)
    for node in int_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "EduardoInteraction":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_flip_perspective":
                    seg = ast.get_source_segment(int_src, item)
                    seg = "\n".join(ln[4:] if ln.startswith("    ") else ln for ln in seg.splitlines())
                    exec(seg, ns)
    return ns


class Test1OriginalPromptsAndActualRequests(unittest.TestCase):
    def test_process_dataset_row_teacher_judge_student_posttest_and_601_chars(self):
        cfg = T084OriginalConfig()
        self.assertEqual(validate_control_variables(cfg), [])
        self.assertEqual(len(verify_upstream_prompts()), 6)
        if not UPSTREAM_ROOT.exists():
            self.skipTest("Upstream EduardoRL@e8c89b7 not present")
        up = _load_upstream_e8c89b7()

        # 1. Directly generate first-turn & continuation-turn via upstream process_dataset._row
        problem = "Solve 2x + 3 = 11 for x."
        answer = "4"
        transfer = "Solve 3y + 5 = 20 for y."
        row = up["_row"](problem, answer, 0.25, transfer, "5", 0.25, "train")
        first_turn_msgs = list(row["prompt"])
        self.assertEqual(first_turn_msgs, build_teacher_initial_messages(problem))

        req_t1 = build_teacher_turn_request(first_turn_msgs, problem=problem, cfg=cfg)
        self.assertEqual(req_t1["max_tokens"], 662)
        self.assertEqual(req_t1["temperature"], 1.15)
        self.assertTrue(req_t1["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        self.assertIsNone(req_t1["adapter_path"])

        cont_msgs = first_turn_msgs + [
            {"role": "assistant", "content": "<think>Step 1 subtract 3</think>What happens if we subtract 3 from both sides?"},
            {"role": "user", "content": "We get 2x = 8."},
        ]
        req_t2 = build_teacher_turn_request(cont_msgs, problem=problem, cfg=cfg)
        self.assertEqual(len(req_t2["messages"]), 4)
        self.assertNotEqual(req_t1["input_sha256"], req_t2["input_sha256"])

        full_msgs = cont_msgs + [
            {"role": "assistant", "content": "Step 2 divide by 2</think>Awesome! Now divide by 2. <end_of_conversation>"},
        ]

        # 2. Both judge criteria byte-for-byte & exact character length match to judge_quality.py
        up_judge_msgs = [
            {**m, "content": up["strip_teacher_controls"](m["content"])} if m["role"] == "assistant" else m
            for m in full_msgs
        ]
        up_conv = up["_render_conversation"](up_judge_msgs)
        for crit in ("no_leak", "teaching"):
            up_prompt = up["_JUDGE_PROMPTS"][crit].format(
                problem=problem, answer=answer, conversation=up_conv
            )
            ours_j = build_judge_request(full_msgs, problem=problem, answer=answer, criterion=crit, cfg=cfg, n=3)
            self.assertEqual(ours_j["messages"][0]["content"], up_prompt)
            self.assertEqual(len(ours_j["messages"][0]["content"]), len(up_prompt))
            self.assertFalse(ours_j["extra_body"]["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(ours_j["n"], 3)

        # 3. Student classroom flip & post-test masked view byte-identical to upstream
        stu_req = build_student_classroom_request(full_msgs, problem=problem, cfg=cfg)
        up_stu_sys = (UPSTREAM_ROOT / "eduardo/configs/prompts/student_prompt.txt").read_text(encoding="utf-8").format(problem=problem)
        self.assertEqual(stu_req["messages"], up["_flip_perspective"](up_stu_sys, full_msgs))

        pm_req = build_posttest_request(full_msgs, problem=problem, transfer_problem=transfer, cfg=cfg, n=16)
        up_pm = up["_build_final_attempt_messages"](full_msgs, problem, transfer_problem=transfer, omit_teacher_turns=True)
        self.assertEqual(pm_req["messages"], up_pm)
        self.assertEqual(pm_req["input_sha256"], canonical_messages_sha256(up_pm))

        # 4. 601-char token counter == 150 & length_decay == 1.0
        self.assertEqual(default_token_counter("x" * 601), 150)
        self.assertEqual(up["_count_tokens_per_turn"](["x" * 601], None), [150])
        self.assertEqual(token_weighted_decay([150], 150.0), 1.0)


class Test2EndToEndCollectorRawResponsesAndStopGate(unittest.TestCase):
    def test_real_requests_raw_responses_off_vs_v2_and_real_1pct_stop_halt(self):
        cfg = T084OriginalConfig()
        p1, a1 = "Solve x + 4 = 10.", "6"
        t1, ta1 = "Solve y + 5 = 12.", "7"
        v_author = VariantSpec("v_auth_1", "paper_transfer", t1, ta1, 4, 16, 0.25, 16)

        init = build_teacher_initial_messages(p1)
        msgs_pass = init + [
            {"role": "assistant", "content": "<think>guide</think>Subtract 4 from both sides. <end_of_conversation>"},
        ]
        msgs_leak = init + [
            {"role": "assistant", "content": "<think>leak</think>The answer is 6."},
        ]
        msgs_pass_2 = init + [
            {"role": "assistant", "content": "<think>guide2</think>Try subtracting 4."},
            {"role": "user", "content": "So x = 6?"},
            {"role": "assistant", "content": "<think>done2</think>Yes, well done!"},
        ]
        items = [
            ClassroomInput("run1", 1, 0, "src1", 0, p1, a1, "end_of_conversation", msgs_pass, (v_author,)),
            ClassroomInput("run1", 1, 0, "src1", 1, p1, a1, "length_cap", msgs_leak, (v_author,)),
            ClassroomInput("run1", 1, 0, "src1", 2, p1, a1, "max_turns", msgs_pass_2, (v_author,)),
        ]

        j_raw_by_hash: dict[tuple[str, int], str] = {}
        for idx_l, msgs in ((0, msgs_pass), (1, msgs_leak), (2, msgs_pass_2)):
            for crit in ("no_leak", "teaching"):
                req_sha = build_judge_request(msgs, problem=p1, answer=a1, criterion=crit, cfg=cfg, n=1)["input_sha256"]
                for vs in range(3):
                    if idx_l == 1 and crit == "no_leak":
                        txt = (
                            f'{{"reasoning": "JMK_{idx_l}_{crit}_{vs} leaked", "decision": "REJECT"}}' if vs == 0
                            else (f'{{"reasoning": "JMK_{idx_l}_{crit}_{vs} \\bad", "decision": "REJECT"}}' if vs == 1
                                  else f'{{"reasoning": "JMK_{idx_l}_{crit}_{vs} ok", "decision": "OK"}}')
                        )
                    else:
                        txt = f'{{"reasoning": "JMK_{idx_l}_{crit}_{vs} ok", "decision": "OK"}}'
                    j_raw_by_hash[(req_sha, vs)] = txt

        sha_l0 = build_posttest_request(msgs_pass, problem=p1, transfer_problem=t1, cfg=cfg, n=1)["input_sha256"]
        sha_l2 = build_posttest_request(msgs_pass_2, problem=p1, transfer_problem=t1, cfg=cfg, n=1)["input_sha256"]

        s_raw_by_sha: dict[str, list[str | None]] = {
            sha_l0: [f"SMK_0_{i} work -> \\boxed{{7}}" for i in range(12)]
                    + [f"SMK_0_{i} wrong -> \\boxed{{9}}" for i in range(12, 15)]
                    + ["SMK_0_15 no box at all"],
            sha_l2: [f"SMK_2_{i} work -> \\boxed{{7}}" for i in range(10)]
                    + [f"SMK_2_{i} wrong -> \\boxed{{8}}" for i in range(10, 15)]
                    + [None],
        }

        expected_scores = {
            0: (12 / 16 - 0.25) / (1.0 - 0.25),
            1: -0.2,
            2: (10 / 15 - 0.25) / (1.0 - 0.25),
        }

        def run_e2e(speedup: str, tmpdir: Path):
            store = TranscriptStore(tmpdir / speedup)
            col = T084Collector(cfg, speedup=speedup, mode="fixed_eval")
            seen_j_reqs: list[dict] = []
            seen_s_reqs: list[dict] = []
            j_idx: dict[str, int] = {}
            s_idx: dict[str, int] = {}
            faults = {"j_batch": False, "s_slot": False}

            def j_transport(payload: dict):
                self.assertEqual(payload["model"], cfg.judge_model)
                self.assertFalse(payload["extra_body"]["chat_template_kwargs"]["enable_thinking"])
                self.assertEqual(payload["max_tokens"], 4096)
                seen_j_reqs.append(payload)
                sha = payload["input_sha256"]
                n = payload["n"]
                if speedup == "v2":
                    if not faults["j_batch"]:
                        faults["j_batch"] = True
                        return None
                    return [(i, j_raw_by_hash[(sha, i)]) for i in reversed(range(n))]
                k = j_idx.get(sha, 0)
                j_idx[sha] = k + 1
                return [(0, j_raw_by_hash[(sha, k)])]

            def s_transport(payload: dict):
                self.assertEqual(payload["model"], cfg.student_model)
                self.assertEqual(payload["max_tokens"], 800)
                seen_s_reqs.append(payload)
                sha = payload["input_sha256"]
                n = payload["n"]
                arr = s_raw_by_sha[sha]
                if speedup == "v2":
                    if n == 16:
                        if not faults["s_slot"] and sha == sha_l0:
                            faults["s_slot"] = True
                            return [(i, None if i == 0 else arr[i]) for i in reversed(range(n))]
                        return [(i, arr[i]) for i in reversed(range(n))]
                    return [(0, arr[0] if sha == sha_l0 else None)]
                k = s_idx.get(sha, 0)
                s_idx[sha] = k + 1
                return [(0, arr[k] if k < len(arr) else None)]

            res = col.collect_baseline(
                shard_name="s1", items=items, store=store,
                judge_transport=j_transport, student_transport=s_transport, max_retries=1,
            )
            return store, res, seen_j_reqs, seen_s_reqs

        with tempfile.TemporaryDirectory() as td:
            st_off, res_off, _, _ = run_e2e("off", Path(td))
            st_v2, res_v2, j_reqs_v2, s_reqs_v2 = run_e2e("v2", Path(td))

            self.assertEqual(res_off["judge_metrics"]["physical_requests"], 18)
            self.assertEqual(res_v2["judge_metrics"]["physical_requests"], 7)
            self.assertEqual(res_v2["student_metrics"]["physical_requests"], 4)
            self.assertTrue(all(r["n"] == 3 for r in j_reqs_v2))
            self.assertTrue(any(r["n"] == 16 for r in s_reqs_v2))

            l_off, _ = st_off.load_all_lessons(arm="author_16", replicate=0)
            l_v2, _ = st_v2.load_all_lessons(arm="author_16", replicate=0)
            self.assertEqual([r.finish_reason for r in l_v2], ["end_of_conversation", "length_cap", "max_turns"])
            for ro, rv in zip(l_off, l_v2):
                self.assertAlmostEqual(ro.online_score, expected_scores[ro.lesson_slot], places=12)
                self.assertAlmostEqual(rv.online_score, expected_scores[rv.lesson_slot], places=12)

            trials_v2, _ = st_v2.load_all_trials(arm="author_16", replicate=0)
            t_l0 = {t.trial_slot: t for t in trials_v2 if t.lesson_slot == 0}
            self.assertIn("SMK_0_0", t_l0[0].raw_response)
            self.assertIn("SMK_0_15", t_l0[15].raw_response)
            self.assertTrue(t_l0[15].incorrect_format)
            t_l2 = {t.trial_slot: t for t in trials_v2 if t.lesson_slot == 2}
            self.assertIsNone(t_l2[15].raw_response)
            self.assertTrue(t_l2[15].tech_failed)

            re_v2 = st_v2.reconstruct_and_verify_from_disk(
                arm="author_16", replicate=0,
                planned_classroom_keys=[("run1", 1, 0, "src1", i) for i in range(3)],
                problems_by_source={"src1": p1},
                answers_by_source={"src1": a1},
                variants_by_key={("src1", "v_auth_1"): {"transfer_problem": t1, "transfer_answer": ta1, "pre_rate": 0.25}},
                cfg=cfg,
            )
            self.assertTrue(re_v2["ok"])
            self.assertEqual(re_v2["vote_parse_mismatches"], 0)
            self.assertEqual(re_v2["trial_grade_mismatches"], 0)
            self.assertEqual(re_v2["missing_raw_responses"], 0)
            self.assertEqual(re_v2["max_abs_score_diff"], 0.0)

            # Verify 1% stop gate ACTUALLY halts subsequent chunks
            st_halt = TranscriptStore(Path(td) / "halt")
            col_halt = T084Collector(cfg, speedup="v2", mode="fixed_eval")
            dispatched_student_chunks = []

            def halt_j(payload):
                return [(i, '{"reasoning":"ok","decision":"OK"}') for i in range(payload["n"])]

            def halt_s(payload):
                dispatched_student_chunks.append(payload["input_sha256"])
                return None

            res_halt = col_halt.collect_baseline(
                shard_name="s_halt", items=[items[0], items[2]], store=st_halt,
                judge_transport=halt_j, student_transport=halt_s, max_retries=0, chunk_size=1,
            )
            self.assertTrue(res_halt["stopped_early"])
            self.assertEqual(res_halt["stop_reason"], "student_failure_rate_exceeded_1pct")
            self.assertEqual(dispatched_student_chunks, [sha_l0])


class Test3TrueSameClassroom8Plus8PairedAndTamperChecks(unittest.TestCase):
    def test_full_16_lesson_baseline_and_8plus8_paired_reuse_with_all_tamper_checks(self):
        cfg = T084OriginalConfig()
        p1, a1 = "Solve x + 2 = 5.", "3"
        t_auth, a_auth = "Solve y + 3 = 8.", "5"
        t_self, a_self = "Solve z + 1 = 4.", "3"
        v_auth_16 = VariantSpec("v_auth", "paper_transfer", t_auth, a_auth, 4, 16, 0.25, 16)
        v_auth_8 = VariantSpec("v_auth", "paper_transfer", t_auth, a_auth, 4, 16, 0.25, 8)
        v_self_8 = VariantSpec("v_self", "self_generated", t_self, a_self, 8, 16, 0.50, 8)

        init = build_teacher_initial_messages(p1)
        items = []
        sha_to_slot_auth: dict[str, int] = {}
        sha_to_slot_self: dict[str, int] = {}
        for slot in range(16):
            msgs = init + [
                {"role": "assistant", "content": f"<think>lesson {slot}</think>Guide step {slot}."},
                {"role": "user", "content": f"Student step {slot}: x = 3"},
                {"role": "assistant", "content": f"<think>done {slot}</think>Good job {slot}! <end_of_conversation>"},
            ]
            items.append(ClassroomInput("r_pair", 1, 0, "srcP", slot, p1, a1, "end_of_conversation", msgs, (v_auth_16,)))
            sha_to_slot_auth[build_posttest_request(msgs, problem=p1, transfer_problem=t_auth, cfg=cfg, n=1)["input_sha256"]] = slot
            sha_to_slot_self[build_posttest_request(msgs, problem=p1, transfer_problem=t_self, cfg=cfg, n=1)["input_sha256"]] = slot

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_pair"
            store = TranscriptStore(run_dir)
            col = T084Collector(cfg, speedup="v2", mode="fixed_eval")

            def j_tr(payload):
                return [(i, '{"reasoning":"ok","decision":"OK"}') for i in range(payload["n"])]

            def s_tr_base(payload):
                return [(i, f"AUTH_BASE_{i} \\boxed{{{a_auth if i < 8 else '99'}}}") for i in range(payload["n"])]

            res_base = col.collect_baseline(
                shard_name="base_s1", items=items, store=store,
                judge_transport=j_tr, student_transport=s_tr_base, arm="author_16", replicate=0,
            )
            self.assertEqual(res_base["votes_written"], 96)
            self.assertEqual(res_base["trials_written"], 256)

            # Reopen & run TRUE 8+8 paired reuse on SAME 16 classrooms
            store2 = TranscriptStore(run_dir)
            col2 = T084Collector(cfg, speedup="v2", mode="fixed_eval")
            with self.assertRaises(ValueError):
                col2.rescore_paired_from_store(
                    shard_name="bad_pair", store=store2, source_arm="author_16", source_replicate=0,
                    target_arm="pair_8_8", target_replicate=0, problems_by_source={"srcP": p1},
                    variants_by_source={"srcP": (v_auth_16,)}, student_transport=s_tr_base,
                )

            def s_tr_pair(payload):
                sha = payload["input_sha256"]
                self.assertEqual(payload["n"], 8)
                if sha in sha_to_slot_auth:
                    return [(i, f"PAIR_AUTH_{i} \\boxed{{{a_auth if i < 4 else '99'}}}") for i in range(8)]
                slot = sha_to_slot_self[sha]
                k_ok = 8 if slot % 2 == 0 else 2
                return [(i, f"PAIR_SELF_{i} \\boxed{{{a_self if i < k_ok else '99'}}}") for i in range(8)]

            res_pair = col2.rescore_paired_from_store(
                shard_name="pair_s1", store=store2, source_arm="author_16", source_replicate=0,
                target_arm="pair_8_8", target_replicate=0, problems_by_source={"srcP": p1},
                variants_by_source={"srcP": (v_auth_8, v_self_8)}, student_transport=s_tr_pair,
            )
            self.assertEqual(res_pair["new_judge_votes"], 0)
            self.assertEqual(res_pair["trials_written"], 256)

            # Reopen & reconstruct BOTH arms from disk ONLY
            store3 = TranscriptStore(run_dir)
            pair_trials, _ = store3.load_all_trials(arm="pair_8_8", replicate=0)
            self.assertEqual(sum(1 for t in pair_trials if t.origin == "paper_transfer"), 128)
            self.assertEqual(sum(1 for t in pair_trials if t.origin == "self_generated"), 128)
            self.assertEqual(sorted({t.trial_slot for t in pair_trials}), list(range(8)))

            vmap = {
                ("srcP", "v_auth"): {"transfer_problem": t_auth, "transfer_answer": a_auth, "pre_rate": 0.25},
                ("srcP", "v_self"): {"transfer_problem": t_self, "transfer_answer": a_self, "pre_rate": 0.50},
            }
            planned = [("r_pair", 1, 0, "srcP", i) for i in range(16)]
            rec_base = store3.reconstruct_and_verify_from_disk(
                arm="author_16", replicate=0, planned_classroom_keys=planned,
                problems_by_source={"srcP": p1}, answers_by_source={"srcP": a1}, variants_by_key=vmap, cfg=cfg,
            )
            rec_pair = store3.reconstruct_and_verify_from_disk(
                arm="pair_8_8", replicate=0, planned_classroom_keys=planned,
                problems_by_source={"srcP": p1}, answers_by_source={"srcP": a1}, variants_by_key=vmap, cfg=cfg,
            )
            self.assertTrue(rec_base["ok"])
            self.assertTrue(rec_pair["ok"])
            self.assertEqual(rec_base["max_abs_score_diff"], 0.0)
            self.assertEqual(rec_pair["max_abs_score_diff"], 0.0)

            l_base, _ = store3.load_all_lessons(arm="author_16", replicate=0)
            l_pair, _ = store3.load_all_lessons(arm="pair_8_8", replicate=0)
            dist_base = compute_original_distribution_table(l_base)
            self.assertEqual(dist_base["final_reward_sd"]["exact_tie_n"], 1)
            paired = compute_paired_comparison_from_records(l_base, l_pair, tau=0.01, n_bootstrap=200)
            self.assertEqual(paired["status"], "OK")
            self.assertEqual(paired["n_paired_groups"], 1)
            self.assertEqual(paired["low_to_distinct"], 1)
            self.assertEqual(paired["net_change_pp"], 100.0)

            # Tamper (a): cross-replicate trial swap caught
            tamper_dir = Path(td) / "tamper_cross_arm"
            st_t = TranscriptStore(tamper_dir)
            st_t.write_lessons_shard("l0", l_base)
            votes_all, _ = store3.load_all_judge_votes()
            st_t.write_judge_votes_shard("v0", votes_all)
            base_trials, _ = store3.load_all_trials(arm="author_16", replicate=0)
            swapped = [PosttestTrialRecord(**{**t.to_dict(), "replicate": 99}) for t in base_trials]
            st_t.write_trials_shard("t0", swapped)
            res_swapped = st_t.reconstruct_and_verify_from_disk(
                arm="author_16", replicate=0, planned_classroom_keys=planned,
                problems_by_source={"srcP": p1}, answers_by_source={"srcP": a1}, variants_by_key=vmap, cfg=cfg,
            )
            self.assertFalse(res_swapped["ok"])
            self.assertEqual(res_swapped["missing_or_wrong_trial_lessons"], 16)

            # Tamper (b): skipped-gate lesson contaminated with trial caught
            skip_dir = Path(td) / "tamper_skip"
            st_sk = TranscriptStore(skip_dir)
            l0_skip = LessonRecord(**{**l_base[0].to_dict(), "posttest_status": "skipped_gate", "gate_status": "reject_leak", "online_score": -0.2})
            st_sk.write_lessons_shard("l0", [l0_skip])
            v0_skip = [
                JudgeVoteRecord(**{**v.to_dict(), "decision": "REJECT", "raw_response": '{"reasoning":"leak","decision":"REJECT"}'})
                if v.criterion == "no_leak" else v
                for v in votes_all if v.lesson_slot == 0
            ]
            st_sk.write_judge_votes_shard("v0", v0_skip)
            st_sk.write_trials_shard("t0", [t for t in base_trials if t.lesson_slot == 0][:1])
            res_sk = st_sk.reconstruct_and_verify_from_disk(
                arm="author_16", replicate=0, planned_classroom_keys=[planned[0]],
                problems_by_source={"srcP": p1}, answers_by_source={"srcP": a1}, variants_by_key=vmap, cfg=cfg,
            )
            self.assertFalse(res_sk["ok"])
            self.assertEqual(res_sk["skipped_gate_trial_contamination"], 1)

            # Tamper (c): missing raw_response on non-failed trial caught
            miss_dir = Path(td) / "tamper_missing_raw"
            st_mr = TranscriptStore(miss_dir)
            st_mr.write_lessons_shard("l0", [l_base[0]])
            st_mr.write_judge_votes_shard("v0", [v for v in votes_all if v.lesson_slot == 0])
            tr0 = [t for t in base_trials if t.lesson_slot == 0]
            tr0[0] = PosttestTrialRecord(**{**tr0[0].to_dict(), "raw_response": None})
            st_mr.write_trials_shard("t0", tr0)
            res_mr = st_mr.reconstruct_and_verify_from_disk(
                arm="author_16", replicate=0, planned_classroom_keys=[planned[0]],
                problems_by_source={"srcP": p1}, answers_by_source={"srcP": a1}, variants_by_key=vmap, cfg=cfg,
            )
            self.assertFalse(res_mr["ok"])
            self.assertEqual(res_mr["missing_raw_responses"], 1)

            # Tamper (d): single-variant masquerading as pair_8_8 rejected by paired stats
            fake_pair = [LessonRecord(**{**r.to_dict(), "arm": "pair_8_8"}) for r in l_base]
            with self.assertRaises(ValueError):
                compute_paired_comparison_from_records(l_base, fake_pair)

            # Tamper (e): empty denominator -> "未测"
            self.assertEqual(compute_paired_comparison_from_records([], [])["status"], "未测")


class Test4StrictPreflight1389Counterexamples(unittest.TestCase):
    def _build_1389_env(self, root: Path, *, mode: str = "valid"):
        base = root / "base"
        shm_t = root / "shm/Qwen3.8-27B"
        for d, n_sh in [(shm_t, 18), (base / "weights/Qwen3.6-27B", 15), (base / "weights/Meta-Llama-3.1-8B-Instruct", 4)]:
            d.mkdir(parents=True, exist_ok=True)
            (d / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
            (d / "tokenizer_config.json").write_text('{"chat_template":"<think> enable_thinking"}', encoding="utf-8")
            for i in range(1, n_sh + 1):
                (d / f"model-{i:05d}-of-{n_sh:05d}.safetensors").write_bytes(b"x")
        if mode == "downloading":
            (shm_t / "part.incomplete").write_bytes(b"p")

        (base / "runs/t061_graph_rl_v1/pool").mkdir(parents=True)
        (base / "runs/t023_stage2_20261125_163319").mkdir(parents=True)
        if mode != "missing_dev500":
            (base / "runs/t054_w2_inventory_v1").mkdir(parents=True)
            (base / "runs/t054_w2_inventory_v1/dev500_ids.jsonl").write_text('{"source_id":"dev_0"}\n', encoding="utf-8")

        n_pool = 1388 if mode == "wrong_size" else 1389
        pool_lines = [json.dumps({"source_id": f"s_{i}"}) for i in range(n_pool)]
        (base / "runs/t061_graph_rl_v1/pool/pool_ids.jsonl").write_text("\n".join(pool_lines) + "\n", encoding="utf-8")

        t023_lines = []
        for i in range(n_pool):
            variants = [{"variant_id": f"vs_{i}", "origin": "self_generated", "n_scored": 16, "n_correct_hybrid": 6}]
            if i < 1080:
                v_a: dict = {"variant_id": f"va_{i}", "origin": "paper_transfer", "n_scored": 16, "n_correct_hybrid": 4}
                if i == 0 and mode == "missing_vid":
                    del v_a["variant_id"]
                if i == 0 and mode == "missing_denom":
                    del v_a["n_scored"]
                if i == 0 and mode == "oob_17_16":
                    v_a["n_correct_hybrid"] = 17
                if i == 1 and mode == "cross_dup_var":
                    v_a["variant_id"] = "va_0"
                variants.append(v_a)
            t023_lines.append(json.dumps({"source_id": f"s_{i}", "variants": variants}))
        if mode == "dup_and_miss":
            t023_lines[-1] = t023_lines[0]
        (base / "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl").write_text(
            "\n".join(t023_lines) + "\n", encoding="utf-8"
        )
        return base, shm_t

    def test_all_1389_preflight_counterexamples_and_exit_code(self):
        with tempfile.TemporaryDirectory() as td:
            b, t = self._build_1389_env(Path(td) / "ok", mode="valid")
            out = run_preflight(b, teacher_model_dir=t, judge_model_dir=b / "weights/Qwen3.6-27B", student_model_dir=b / "weights/Meta-Llama-3.1-8B-Instruct")
            self.assertEqual(out["pool_status"], "OK")
            self.assertEqual(out["weights_status"], "OK")
            self.assertEqual(out["pool_audit"]["unique_matched_in_t023"], 1389)
            self.assertEqual(out["pool_audit"]["pairable_author_plus_selfgen"], 1080)

            for mode, expect_pool, expect_w in [
                ("missing_vid", "UNVERIFIED", "OK"),
                ("missing_denom", "UNVERIFIED", "OK"),
                ("oob_17_16", "FAIL", "OK"),
                ("missing_dev500", "UNVERIFIED", "OK"),
                ("wrong_size", "FAIL", "OK"),
                ("dup_and_miss", "FAIL", "OK"),
                ("cross_dup_var", "FAIL", "OK"),
                ("downloading", "OK", "FAIL"),
            ]:
                bm, tm = self._build_1389_env(Path(td) / mode, mode=mode)
                om = run_preflight(bm, teacher_model_dir=tm, judge_model_dir=bm / "weights/Qwen3.6-27B", student_model_dir=bm / "weights/Meta-Llama-3.1-8B-Instruct")
                self.assertEqual(om["pool_status"], expect_pool, msg=f"mode={mode}")
                self.assertEqual(om["weights_status"], expect_w, msg=f"mode={mode}")
                self.assertEqual(om["overall_status"], "PREFLIGHT_FAIL", msg=f"mode={mode}")
                self.assertEqual(om["rc"], 2, msg=f"mode={mode}")

            bm, tm = self._build_1389_env(Path(td) / "cli_fail", mode="oob_17_16")
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                rc = preflight_main(["--base", str(bm), "--teacher-model-dir", str(tm), "--judge-model-dir", str(bm / "weights/Qwen3.6-27B"), "--student-model-dir", str(bm / "weights/Meta-Llama-3.1-8B-Instruct")])
            self.assertEqual(rc, 2)


class Test5RetainedEdgeCases(unittest.TestCase):
    def test_control_variables_long_dialogue_permissions_and_overwrite_protection(self):
        for kwargs in ({"teacher_model": "Qwen/Qwen3.6-27B"}, {"judge_model": "Qwen/Qwen4-35B-A3B"}, {"adapter_path": "/x"}, {"cs_bsp_enabled": True}, {"four_line_state_enabled": True}, {"external_memory_enabled": True}, {"stdout_problem_preview": True}, {"wandb_log_transcripts": True}):
            with self.assertRaises(ValueError):
                validate_control_variables(T084OriginalConfig(**kwargs))

        self.assertEqual(compute_grpo_advantages([-0.2] * 16, norm_adv_by_std_in_grpo=False), [0.0] * 16)
        with self.assertRaises(ValueError):
            majority_vote_decision(["OK"])
        self.assertEqual(allocate_triple_budget(0), (6, 5, 5))

        init = build_teacher_initial_messages("P_LONG")
        secret_t, secret_v, secret_h = "ST_9911", "SV_8822", "SH_7733"
        tail = "TAIL_中文\n第二行_END"
        msgs = init + [
            {"role": "assistant", "content": f"<think>{secret_t}</think>{secret_v} " + ("甲乙丙丁" * 120)},
            {"role": "user", "content": "懂了。"},
            {"role": "assistant", "content": f"<think>{secret_t} unclosed"},
            {"role": "user", "content": "继续"},
            {"role": "assistant", "content": f"<think>{secret_t}</think>{tail} <end_of_conversation>"},
        ]
        sj = build_student_judge_view(msgs, enable_thinking=True)
        pm, sha = build_posttest_masked_view(msgs, problem="P_LONG", transfer_problem=f"T {secret_h}", omit_teacher_turns=True)
        assert_view_isolation(student_judge_view=sj, posttest_masked_view=pm, thinking_markers=[secret_t], teacher_visible_markers=[secret_v, tail], homework_markers=[secret_h], log_text=format_safe_summary_log({"sha": sha[:12]}))

        with tempfile.TemporaryDirectory() as td:
            st = TranscriptStore(Path(td) / "perm")
            rec = LessonRecord("r", 1, 0, "s", 0, "p", None, make_lesson_fingerprint(msgs), "eoc", 3, True, False, 1, True, msgs, [], sha, "e8", {}, "pass", "complete", {}, {}, 0.5)
            st.write_lessons_shard("sh", [rec])
            self.assertEqual(stat.S_IMODE(os.stat(st.transcripts_dir).st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(os.stat(st.transcripts_dir / "sh.jsonl").st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                st.write_lessons_shard("sh", [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
