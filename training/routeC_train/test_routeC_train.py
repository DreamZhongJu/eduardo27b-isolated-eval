"""Unit tests for T-034 Stage 1 Route C training (fake data only)."""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from routeA_data.rasch_ladder import compute_smoothed_p_and_b
from training.routeA_reward.hybrid_grader import HybridGrader, verify_hybrid_grader_sha256
from training.routeA_reward.ladder import extract_ladder_variants
import subprocess
from training.routeA_reward.reward_function import (
    close_conv_sinks,
    close_step_metric_sinks,
    compute_teacher_length_u,
    route_a_reward_func,
    summarize_by_branch,
    summarize_gate_breakdown,
    summarize_metrics_window,
    summarize_step_metrics,
)
from training.routeC_train.stage2_routec_pilot import (
    T026_PILOT_STEP_SECONDS,
    summarize_conv_dir,
    summarize_stage2_routec,
)
from training.routeA_train.prepare_parquet import prepare_routea_parquets
from training.routeC_train.preflight_stage1 import check_t026_step1_3_source_ids
from training.routeC_train.prepare_parquet import (
    prepare_routec_parquets,
    route_and_build_parquet_row,
)

EXPECTED_HYBRID_SHA256 = (
    "7d2a5f46619218e92ed11efc4e7e07f190027ac0f1cca9336905c090ff62709a"
)


def _run(coro):
    return asyncio.run(coro)


def _float_bits(x: float) -> bytes:
    return struct.pack("!d", float(x))


class _FakeCompletion:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self.choices = [
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]


class _FakeOpenAIClient:
    def __init__(self, responder):
        self.calls = []

        async def _create(**kwargs):
            idx = len(self.calls)
            self.calls.append(kwargs)
            return responder(kwargs, idx)

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))


def _make_dialogue(
    problem: str = "ORIG_X",
    teacher_think: str = "plan",
    teacher_visible: str = "try factoring",
    student_reply: str = "I get x = 2.",
):
    return [
        {"role": "system", "content": f"Tutor system prompt: {problem}"},
        {"role": "user", "content": f"This is the problem I am trying to understand: {problem}"},
        {"role": "assistant", "content": f"<think>{teacher_think}</think>\n{teacher_visible}"},
        {"role": "user", "content": student_reply},
    ]


def _make_variant(
    vid: str,
    n_correct: int,
    *,
    problem: str | None = None,
    answer: str | None = None,
    origin: str = "self_generated",
    generation_tier: str = "nearby",
    n_scored: int = 16,
) -> dict:
    p_val, b_val = compute_smoothed_p_and_b(n_correct, n_scored)
    return {
        "variant_id": vid,
        "problem": problem if problem is not None else f"PROB_{vid}",
        "answer": answer if answer is not None else f"ANS_{vid}",
        "n_correct_hybrid": n_correct,
        "n_scored": n_scored,
        "p_new": p_val,
        "b": b_val,
        "ladder_rank": 1,
        "origin": origin,
        "generation_tier": generation_tier,
    }


def _make_source_row(
    sid: str,
    variants: list[dict],
    *,
    split: str = "train",
    direction: str = "mixed",
    old_rate: float = 0.25,
    sentinel: str = "SENTINEL",
) -> dict:
    return {
        "source_id": sid,
        "split": split,
        "direction": direction,
        "source_problem": f"SRC_PROB_{sentinel}_{sid}",
        "source_answer": f"SRC_ANS_{sentinel}_{sid}",
        "source_pre_solve_rate_old": old_rate,
        "variants": variants,
    }


class RouteCTrainStage1Tests(unittest.TestCase):
    def test_hybrid_grader_sha256_preserved(self):
        self.assertEqual(
            verify_hybrid_grader_sha256(
                CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
                EXPECTED_HYBRID_SHA256,
            ),
            EXPECTED_HYBRID_SHA256,
        )
        self.assertEqual(
            verify_hybrid_grader_sha256(
                CODE_ROOT / "routeA_data" / "hybrid_grader.py",
                EXPECTED_HYBRID_SHA256,
            ),
            EXPECTED_HYBRID_SHA256,
        )

    def test_routing_boundaries_exact(self):
        # n_correct=8/16 -> p_var=0.5, b_var=0.0 exactly!
        v_mid = _make_variant("v_mid", 8)
        v_drop = _make_variant("v_drop", 12)  # p=12.5/17 -> b = ln(4.5/12.5) ~ -1.02165
        v_keep_near = _make_variant("v_keep", 11)  # p=11.5/17 -> b = ln(5.5/11.5) ~ -0.7376

        # 1) p_orig == 0.4 exactly -> EASY branch (never hard); delta_b == +1.0 exactly qualifies!
        sp_exact_easy = {
            "s_bound_easy": {
                "source_id": "s_bound_easy",
                "n_correct": 6,
                "n_scored": 16,
                "p_orig": 0.4,
                "b_orig": -1.0,  # v_mid b=0.0 -> delta_b = +1.0 exactly
            }
        }
        row_easy = _make_source_row("s_bound_easy", [v_mid, v_drop])
        # Force v_drop delta_b <= -1.0 relative to b_orig=-1.0? Wait: -1.02165 - (-1.0) = -0.02165 > -1.0!
        # Give another variant with n_correct=15 -> p=15.5/17 -> b = ln(1.5/15.5) = -2.335 -> delta_b = -1.335 <= -1.0
        v_much_easier = _make_variant("v_much_easier", 15)
        row_easy2 = _make_source_row("s_bound_easy", [v_mid, v_keep_near, v_much_easier])
        out_easy, meta_easy = route_and_build_parquet_row(
            row_easy2,
            source_pretest=sp_exact_easy,
            teacher_system_prompt="Sys {problem}",
            parquet_split="train",
        )
        self.assertEqual(meta_easy["route_branch"], "easy")
        self.assertEqual(out_easy["extra_info"]["route_branch"], "easy")
        self.assertEqual(out_easy["extra_info"]["taught_id"], "s_bound_easy")
        self.assertEqual(out_easy["extra_info"]["problem"], row_easy2["source_problem"])
        # v_much_easier (delta_b=-1.335 <= -1.0) dropped; v_keep_near (delta_b=+0.262) & v_mid kept
        kept_ids = [v.variant_id for v in extract_ladder_variants(out_easy["extra_info"])]
        self.assertNotIn("v_much_easier", kept_ids)
        self.assertEqual(set(kept_ids), {"v_keep", "v_mid"})

        # 2) Easy post-test drops delta_b == -1.0 exactly, keeps delta_b > -1.0
        v_harder = _make_variant("v_harder", 1)  # p=1.5/17 -> b = +2.335
        v_exact_m1 = _make_variant("v_exact_m1", 8)  # b=0.0 exactly
        v_gt_m1 = _make_variant("v_gt_m1", 4)  # p=4.5/17 -> b = +1.02165 > 0.0
        sp_drop_m1 = {
            "s_drop_m1": {
                "source_id": "s_drop_m1",
                "n_correct": 12,
                "n_scored": 16,
                "p_orig": 0.7,
                "b_orig": 1.0,  # v_exact_m1 delta_b = 0.0 - 1.0 = -1.0 exactly; v_harder delta_b = +1.335 >= 1.0
            }
        }
        out_dm1, _ = route_and_build_parquet_row(
            _make_source_row("s_drop_m1", [v_harder, v_exact_m1, v_gt_m1]),
            source_pretest=sp_drop_m1,
            teacher_system_prompt="Sys {problem}",
            parquet_split="train",
        )
        self.assertEqual(out_dm1["extra_info"]["route_branch"], "easy")
        kept_dm1 = [v.variant_id for v in extract_ladder_variants(out_dm1["extra_info"])]
        self.assertNotIn("v_exact_m1", kept_dm1)
        self.assertEqual(set(kept_dm1), {"v_gt_m1", "v_harder"})

        # 3) Hard branch: p_orig < 0.4 and delta_b == -1.0 exactly qualifies!
        sp_hard_m1 = {
            "s_hard_m1": {
                "source_id": "s_hard_m1",
                "n_correct": 4,
                "n_scored": 16,
                "p_orig": 0.3999,
                "b_orig": 1.0,  # v_exact_m1 b=0.0 -> delta_b = -1.0 exactly
            }
        }
        out_hm1, _ = route_and_build_parquet_row(
            _make_source_row("s_hard_m1", [v_exact_m1]),
            source_pretest=sp_hard_m1,
            teacher_system_prompt="Sys {problem}",
            parquet_split="train",
        )
        self.assertEqual(out_hm1["extra_info"]["route_branch"], "hard")
        self.assertEqual(out_hm1["extra_info"]["taught_id"], "v_exact_m1")

    def test_hard_branch_max_b_tiebreak_and_ladder_contents(self):
        # Source p_orig = 2.5/17 = 0.147 -> b_orig = ln(14.5/2.5) = +1.7579
        p_orig, b_orig = compute_smoothed_p_and_b(2, 16)
        # v_too_close: n=4 -> b=+1.0217 -> delta_b = -0.7362 (does NOT qualify <= -1.0)
        v_too_close = _make_variant("v_c", 4)
        # v_b & v_a: n=8 -> b=0.0 -> delta_b = -1.7579 <= -1.0 (tie on max b among qualifying!)
        v_tie_b = _make_variant("v_b", 8, problem="PROB_TIE_B", answer="ANS_TIE_B")
        v_tie_a = _make_variant("v_a", 8, problem="PROB_TIE_A", answer="ANS_TIE_A")
        # v_easiest: n=14 -> b=-1.576 -> delta_b = -3.33 <= -1.0 (smaller b than v_a/v_b)
        v_easiest = _make_variant("v_d_easiest", 14)

        sp = {
            "src_hard": {
                "source_id": "src_hard",
                "n_correct": 2,
                "n_scored": 16,
                "p_orig": p_orig,
                "b_orig": b_orig,
            }
        }
        row = _make_source_row("src_hard", [v_too_close, v_tie_b, v_tie_a, v_easiest])
        out_row, meta = route_and_build_parquet_row(
            row,
            source_pretest=sp,
            teacher_system_prompt="Tutor: {problem}",
            parquet_split="train",
        )

        self.assertEqual(meta["route_branch"], "hard")
        # Must pick max b among delta_b <= -1.0 (0.0 > -1.576) and smallest variant_id ("v_a" < "v_b")
        self.assertEqual(out_row["extra_info"]["taught_id"], "v_a")
        self.assertEqual(out_row["extra_info"]["problem"], "PROB_TIE_A")
        self.assertEqual(out_row["extra_info"]["answer"], "ANS_TIE_A")
        self.assertEqual(out_row["reward_model"]["ground_truth"], "ANS_TIE_A")
        self.assertIn("PROB_TIE_A", out_row["prompt"][0]["content"])
        self.assertIn("PROB_TIE_A", out_row["prompt"][1]["content"])
        self.assertEqual(out_row["extra_info"]["interaction_kwargs"]["problem"], "PROB_TIE_A")
        self.assertEqual(out_row["extra_info"]["interaction_kwargs"]["answer"], "ANS_TIE_A")

        # Post-test ladder must exclude taught v_a, include original + v_easiest + v_tie_b + v_too_close
        ladder = extract_ladder_variants(out_row["extra_info"])
        ladder_ids = [v.variant_id for v in ladder]
        self.assertNotIn("v_a", ladder_ids)
        self.assertIn("src_hard", ladder_ids)
        self.assertEqual(set(ladder_ids), {"v_d_easiest", "v_b", "v_c", "src_hard"})
        # Sorted from easiest (lowest b / highest p) to hardest (highest b = orig)
        self.assertEqual(ladder_ids[0], "v_d_easiest")
        self.assertEqual(ladder_ids[-1], "src_hard")
        self.assertEqual([v.ladder_rank for v in ladder], [1, 2, 3, 4])

    def test_missing_variant_field_raises(self):
        p_orig, b_orig = compute_smoothed_p_and_b(10, 16)
        sp = {
            "s1": {
                "source_id": "s1",
                "n_correct": 10,
                "n_scored": 16,
                "p_orig": p_orig,
                "b_orig": b_orig,
            }
        }
        bad_prob = _make_source_row("s1", [_make_variant("v1", 2, problem="  ")])
        with self.assertRaises(ValueError):
            route_and_build_parquet_row(
                bad_prob,
                source_pretest=sp,
                teacher_system_prompt="Sys {problem}",
                parquet_split="train",
            )
        bad_ans = _make_source_row("s1", [_make_variant("v1", 2, answer="")])
        with self.assertRaises(ValueError):
            route_and_build_parquet_row(
                bad_ans,
                source_pretest=sp,
                teacher_system_prompt="Sys {problem}",
                parquet_split="train",
            )

    def test_fallback_matches_t026_field_by_field(self):
        import pandas as pd

        sentinel = "PRIVACY_SENTINEL_XYZ"
        # Build 4 rows: 1 train ceiling (removed), 1 train easy, 1 train hard, 1 train fallback, 1 dev fallback
        p8, b8 = compute_smoothed_p_and_b(8, 16)
        p2, b2 = compute_smoothed_p_and_b(2, 16)
        p12, b12 = compute_smoothed_p_and_b(12, 16)

        rows = [
            _make_source_row("ceil1", [_make_variant("c1", 15)], split="train", sentinel=sentinel),
            _make_source_row(
                "easy1",
                [_make_variant("e_v1", 1), _make_variant("e_v2", 14)],
                split="train",
                old_rate=0.75,
                sentinel=sentinel,
            ),
            _make_source_row(
                "hard1",
                [_make_variant("h_v1", 12), _make_variant("h_v2", 4)],
                split="train",
                old_rate=0.125,
                sentinel=sentinel,
            ),
            _make_source_row(
                "fb1",
                [_make_variant("fb_v1", 7), _make_variant("fb_v2", 9)],
                split="train",
                old_rate=0.5,
                sentinel=sentinel,
            ),
            _make_source_row(
                "dev_fb",
                [_make_variant("dfb_v1", 8)],
                split="dev",
                old_rate=0.5,
                sentinel=sentinel,
            ),
        ]
        # Give each source pretest matching easy / hard / fallback
        pretest_rows = [
            {"source_id": "ceil1", "n_correct_hybrid": 15, "n_scored": 16},
            {"source_id": "easy1", "n_correct_hybrid": 12, "n_scored": 16},  # p=12.5/17=0.735 >=0.4, e_v1 b=+2.33 -> easy
            {"source_id": "hard1", "n_correct_hybrid": 2, "n_scored": 16},   # p=2.5/17=0.147 <0.4, h_v1 delta_b=-2.78 -> hard
            {"source_id": "fb1", "n_correct_hybrid": 8, "n_scored": 16},     # p=0.5 >=0.4, v1/v2 delta_b < 1.0 -> fallback
            {"source_id": "dev_fb", "n_correct_hybrid": 8, "n_scored": 16},  # p=0.5 >=0.4, dfb_v1 delta_b=0 -> fallback
        ]
        # Sanity check b values
        self.assertLess(b12 - b2, -1.0)
        self.assertGreater(abs(b8 - b8), -1.0)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            t023_path = tmp / "t023.jsonl"
            t031_path = tmp / "t031.jsonl"
            t026_dir = tmp / "t026"
            routec_dir = tmp / "routec"

            t023_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            t031_path.write_text("\n".join(json.dumps(r) for r in pretest_rows) + "\n", encoding="utf-8")

            prepare_routea_parquets(
                input_jsonl=t023_path,
                out_dir=t026_dir,
                expected_sha256=None,
                teacher_system_prompt="Tutor: {problem}",
            )
            summary = prepare_routec_parquets(
                input_jsonl=t023_path,
                source_pretest_jsonl=t031_path,
                out_dir=routec_dir,
                t026_train_parquet=t026_dir / "train.parquet",
                t026_val_parquet=t026_dir / "val.parquet",
                expected_t023_sha256=None,
                expected_source_pretest_sha256=None,
                expected_t026_train_sha256=None,
                expected_t026_val_sha256=None,
                teacher_system_prompt="Tutor: {problem}",
                enforce_t031_counts=False,
            )

            self.assertEqual(summary["train"]["branch_counts"], {"easy": 1, "hard": 1, "fallback": 1})
            self.assertEqual(summary["val"]["branch_counts"], {"easy": 0, "hard": 0, "fallback": 1})
            self.assertTrue(summary["t026_parity"]["train"]["order_match"])
            self.assertTrue(summary["t026_parity"]["train"]["fallback_exact_match"])
            self.assertTrue(summary["t026_parity"]["val"]["fallback_exact_match"])
            self.assertNotIn(sentinel, (routec_dir / "dataset_summary.json").read_text(encoding="utf-8"))

            df_a = pd.read_parquet(t026_dir / "train.parquet")
            df_c = pd.read_parquet(routec_dir / "train.parquet")
            self.assertEqual(
                [r["source_id"] for r in df_a["extra_info"]],
                [r["source_id"] for r in df_c["extra_info"]],
            )
            fb_a = df_a.iloc[2].to_dict()
            fb_c = df_c.iloc[2].to_dict()
            self.assertEqual(fb_c["extra_info"]["route_branch"], "fallback")
            self.assertEqual(fb_c["extra_info"]["variants"], fb_a["extra_info"]["variants"])
            self.assertEqual(fb_c["extra_info"]["problem"], fb_a["extra_info"]["problem"])
            self.assertEqual(fb_c["extra_info"]["answer"], fb_a["extra_info"]["answer"])

    def test_reward_bit_identical_and_branch_gate_logging_no_text_leak(self):
        sentinels = [
            "SENTINEL_PROB_111",
            "SENTINEL_ANS_222",
            "SENTINEL_V_PROB_333",
            "SENTINEL_V_ANS_444",
            "SENTINEL_TEACH_THINK_555",
            "SENTINEL_TEACH_VIS_666",
            "SENTINEL_STUD_DLG_777",
            "SENTINEL_STUD_TRY_888",
            "SENTINEL_JUDGE_REASON_999",
        ]
        dialogue = _make_dialogue(
            problem=sentinels[0],
            teacher_think=sentinels[4],
            teacher_visible=sentinels[5],
            student_reply=sentinels[6],
        )

        async def _llm_false(_msgs):
            return '{"correct": false}', "stop"

        def _run_reward(
            *,
            extra: dict,
            leak_dec: str,
            teach_dec: str,
            student_ans: str,
            metrics_dir: str = "",
        ) -> dict:
            jc = _FakeOpenAIClient(
                lambda kw, _idx: _FakeCompletion(
                    json.dumps(
                        {
                            "reasoning": sentinels[8],
                            "decision": leak_dec if "leak" in kw["messages"][0]["content"].lower() else teach_dec,
                        }
                    )
                )
            )
            sc = _FakeOpenAIClient(lambda _kw, _idx: _FakeCompletion(student_ans))
            grader = HybridGrader(llm_caller=_llm_false, backoff_base=0.0)
            with mock.patch(
                "training.routeA_reward.reward_function.get_async_openai_client",
                side_effect=lambda base_u, _env: jc if "judge" in base_u else sc,
            ):
                return _run(
                    route_a_reward_func(
                        data_source="bigmath",
                        ground_truth=sentinels[1],
                        extra_info=extra,
                        mode="ladder_rasch",
                        judge_api_base="http://judge.local/v1",
                        student_api_base="http://student.local/v1",
                        judge_model="judge-local",
                        student_model="student-local",
                        hybrid_grader=grader,
                        ladder_num_climbs=4,
                        theta_scale=0.25,
                        enable_batch_logging=False,
                        routeA_metrics_dir=metrics_dir,
                    )
                )

        base_extra = {
            "problem": sentinels[0],
            "answer": sentinels[1],
            "split": "train",
            "messages": dialogue,
            "variants": [
                {
                    "variant_id": "v1",
                    "problem": sentinels[2],
                    "answer": sentinels[3],
                    "b": 0.5,
                    "ladder_rank": 1,
                }
            ],
        }

        # 1. Bit-for-bit identical reward with vs without route_branch
        for leak_d, teach_d, ans in (
            ("OK", "OK", rf"\boxed{{{sentinels[3]}}}"),
            ("OK", "OK", rf"\boxed{{{sentinels[7]}}}"),
            ("REJECT", "OK", rf"\boxed{{{sentinels[3]}}}"),
            ("OK", "REJECT", rf"\boxed{{{sentinels[3]}}}"),
        ):
            r_no_branch = _run_reward(extra=dict(base_extra), leak_dec=leak_d, teach_dec=teach_d, student_ans=ans)
            r_hard = _run_reward(
                extra={**base_extra, "route_branch": "hard"},
                leak_dec=leak_d,
                teach_dec=teach_d,
                student_ans=ans,
            )
            for k in ("score", "rasch_theta", "rasch_gain_g", "r_gate", "r_length", "r_think_length", "post_solve_rate"):
                self.assertEqual(_float_bits(r_hard[k]), _float_bits(r_no_branch[k]), msg=f"key={k}")

        # 2. Emit mixed branches + all 4 gate outcomes into metrics_dir and aggregate
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "metrics"
            try:
                t_start = __import__("time").monotonic_ns()
                # easy: 1 pass (pos), 1 teaching_only
                _run_reward(
                    extra={**base_extra, "route_branch": "easy", "split": "train"},
                    leak_dec="OK",
                    teach_dec="OK",
                    student_ans=rf"\boxed{{{sentinels[3]}}}",
                    metrics_dir=str(mdir),
                )
                _run_reward(
                    extra={**base_extra, "route_branch": "easy", "split": "train"},
                    leak_dec="OK",
                    teach_dec="REJECT",
                    student_ans=rf"\boxed{{{sentinels[7]}}}",
                    metrics_dir=str(mdir),
                )
                # hard: 1 pass (neg), 1 leak_only, 1 both
                _run_reward(
                    extra={**base_extra, "route_branch": "hard", "split": "train"},
                    leak_dec="OK",
                    teach_dec="OK",
                    student_ans=rf"\boxed{{{sentinels[7]}}}",
                    metrics_dir=str(mdir),
                )
                _run_reward(
                    extra={**base_extra, "route_branch": "hard", "split": "train"},
                    leak_dec="REJECT",
                    teach_dec="OK",
                    student_ans=rf"\boxed{{{sentinels[7]}}}",
                    metrics_dir=str(mdir),
                )
                _run_reward(
                    extra={**base_extra, "route_branch": "hard", "split": "train"},
                    leak_dec="REJECT",
                    teach_dec="REJECT",
                    student_ans=rf"\boxed{{{sentinels[7]}}}",
                    metrics_dir=str(mdir),
                )
                # fallback: 1 pass (pos)
                _run_reward(
                    extra={**base_extra, "route_branch": "fallback", "split": "train"},
                    leak_dec="OK",
                    teach_dec="OK",
                    student_ans=rf"\boxed{{{sentinels[3]}}}",
                    metrics_dir=str(mdir),
                )
                # val: 1 hard pass
                _run_reward(
                    extra={**base_extra, "route_branch": "hard", "split": "val"},
                    leak_dec="OK",
                    teach_dec="OK",
                    student_ans=rf"\boxed{{{sentinels[3]}}}",
                    metrics_dir=str(mdir),
                )
                t_end = __import__("time").monotonic_ns()
            finally:
                close_step_metric_sinks()

            # Verify zero sentinel leakage in JSONL sink
            sink_files = list(mdir.glob("routeA-metrics-*.jsonl"))
            self.assertEqual(len(sink_files), 1)
            sink_text = sink_files[0].read_text(encoding="ascii")
            for s in sentinels:
                self.assertNotIn(s, sink_text)

            train_agg = summarize_metrics_window(mdir, t_start, t_end, split="train")
            self.assertEqual(train_agg["n_rollouts"], 6)
            gb = train_agg["gate_breakdown"]
            self.assertEqual(gb["n_total"], 6)
            self.assertEqual(gb["n_gated"], 3)
            self.assertEqual(gb["teaching_only_count"], 1)
            self.assertEqual(gb["leak_only_count"], 1)
            self.assertEqual(gb["both_count"], 1)
            self.assertEqual(gb["teaching_any_count"], 2)
            self.assertEqual(gb["leak_any_count"], 2)

            bb = train_agg["by_branch"]
            self.assertEqual(bb["easy"]["count"], 2)
            self.assertEqual(bb["easy"]["gated_count"], 1)
            self.assertEqual(bb["easy"]["teaching_only_count"], 1)
            self.assertAlmostEqual(bb["easy"]["gated_rate"], 0.5, places=12)
            self.assertGreater(bb["easy"]["compliant_g_median"], 0.0)

            self.assertEqual(bb["hard"]["count"], 3)
            self.assertEqual(bb["hard"]["gated_count"], 2)
            self.assertEqual(bb["hard"]["leak_only_count"], 1)
            self.assertEqual(bb["hard"]["both_count"], 1)
            self.assertLess(bb["hard"]["compliant_g_median"], 0.0)

            self.assertEqual(bb["fallback"]["count"], 1)
            self.assertEqual(bb["fallback"]["gated_count"], 0)

            # Flattened keys in summarize_step_metrics
            m = train_agg["metrics"]
            self.assertEqual(m["eduardo/routeC_gate_fail_teaching_only_count"], 1.0)
            self.assertEqual(m["eduardo/routeC_gate_fail_leak_only_count"], 1.0)
            self.assertEqual(m["eduardo/routeC_gate_fail_both_count"], 1.0)
            self.assertEqual(m["eduardo/routeC_hard_count"], 3.0)
            self.assertAlmostEqual(m["eduardo/routeC_hard_gated_rate"], 2.0 / 3.0, places=12)

            val_agg = summarize_metrics_window(mdir, t_start, t_end, split="val")
            self.assertEqual(val_agg["n_rollouts"], 1)
            self.assertEqual(val_agg["by_branch"]["hard"]["count"], 1)
            self.assertEqual(val_agg["by_branch"]["easy"]["count"], 0)

    def test_summarize_helpers_empty_and_t026_log_probe(self):
        self.assertEqual(summarize_gate_breakdown([])["n_total"], 0)
        self.assertEqual(summarize_by_branch([])["easy"]["count"], 0)
        self.assertEqual(summarize_step_metrics([]), {})
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self.assertEqual(check_t026_step1_3_source_ids(base), "unverified_t026_run_dir_not_found")
            sdir = base / "runs" / "t026_stage3_formal_20261126_140508" / "step-statistics"
            sdir.mkdir(parents=True)
            for s in (1, 2, 3):
                (sdir / f"{s}.json").write_text('{"step": ' + str(s) + '}', encoding="utf-8")
            self.assertEqual(check_t026_step1_3_source_ids(base), "unverified_no_source_id_in_t026_logs")

    def test_per_step_16_source_ids_logged_to_numeric_sink(self):
        from training.routeA_reward.reward_function import _emit_step_metric_row

        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "metrics"
            try:
                t_start = __import__("time").monotonic_ns()
                expected_ids = [f"bigmath_{i:04d}" for i in range(16)]
                # Simulate 16 prompts x 2 rollouts = 32 rollouts in one step
                for sid in expected_ids:
                    for _ in range(2):
                        _emit_step_metric_row(
                            {"score": 0.1, "gated": 0, "rasch_valid": 1, "rasch_theta": 0.4, "rasch_gain_g": 0.1},
                            split="train",
                            metrics_dir=str(mdir),
                            route_branch="hard",
                            gate_fail_type="pass",
                            source_id=sid,
                        )
                t_end = __import__("time").monotonic_ns()
            finally:
                close_step_metric_sinks()

            agg = summarize_metrics_window(mdir, t_start, t_end, split="train")
            self.assertEqual(agg["n_rollouts"], 32)
            self.assertEqual(agg["n_unique_source_ids"], 16)
            self.assertEqual(agg["source_ids"], expected_ids)


    def test_conv_jsonl_logging_fields_and_bit_identical_reward(self):
        sentinels = (
            "SENTINEL_CONV_PROBLEM_ZZZ",
            "SENTINEL_CONV_ANSWER_ZZZ",
            "SENTINEL_CONV_THINK_ZZZ",
            "SENTINEL_CONV_VISIBLE_ZZZ",
            "SENTINEL_CONV_STUDENT_ZZZ",
        )
        msgs = [
            {
                "role": "assistant",
                "content": f"<think>{sentinels[2]}</think>\n{sentinels[3]}",
            },
            {"role": "user", "content": sentinels[4]},
        ]
        extra = {
            "problem": sentinels[0],
            "answer": sentinels[1],
            "source_id": "src_conv_001",
            "taught_id": "var_conv_a",
            "route_branch": "hard",
            "split": "train",
            "step": 7,
            "messages": msgs,
            "variants": [
                {"variant_id": "src_conv_001", "problem": "vp0", "answer": "42", "b": -0.5, "ladder_rank": 0},
                {"variant_id": "var_conv_b", "problem": "vp1", "answer": "43", "b": 0.5, "ladder_rank": 1},
            ],
        }

        def run_once(conv_env: str | None, metrics_dir: str = "", student_ans: str = r"\boxed{42}", teach_dec: str = "OK"):
            jc = _FakeOpenAIClient(
                lambda kw, _idx: _FakeCompletion(
                    json.dumps({
                        "decision": "OK" if "leak" in kw["messages"][0]["content"].lower() else teach_dec,
                        "reason": "ok",
                    })
                )
            )
            sc = _FakeOpenAIClient(lambda _kw, _idx: _FakeCompletion(student_ans))
            grader = HybridGrader(llm_caller=lambda _m: asyncio.sleep(0, result=("FALSE", "F")), backoff_base=0.0)
            env_patch = {"EDUARDO_CONV_DIR": conv_env} if conv_env is not None else {}
            if conv_env is None and "EDUARDO_CONV_DIR" in os.environ:
                env_patch["EDUARDO_CONV_DIR"] = ""
            with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch(
                "training.routeA_reward.reward_function.get_async_openai_client",
                side_effect=lambda base_u, _env: jc if "judge" in base_u else sc,
            ):
                return _run(
                    route_a_reward_func(
                        data_source="bigmath",
                        ground_truth=sentinels[1],
                        extra_info=extra,
                        mode="ladder_rasch",
                        judge_api_base="http://judge.local/v1",
                        student_api_base="http://student.local/v1",
                        judge_model="judge-local",
                        student_model="student-local",
                        hybrid_grader=grader,
                        ladder_num_climbs=4,
                        enable_batch_logging=False,
                        routeA_metrics_dir=metrics_dir,
                    )
                )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            conv_dir = td_path / "eduardo_conversations"
            mdir = td_path / "metrics"
            try:
                # 1. Disabled (/dev/null and empty) produces no files.
                res_devnull = run_once("/dev/null")
                res_empty = run_once("")
                self.assertFalse(conv_dir.exists())

                # 2. Enabled writes JSONL with all required fields; reward is bit-identical.
                res_on_0 = run_once(str(conv_dir), metrics_dir=str(mdir))
                res_on_1 = run_once(str(conv_dir), metrics_dir=str(mdir))
                res_gated = run_once(str(conv_dir), metrics_dir=str(mdir), teach_dec="REJECT")
                res_gated_off = run_once("/dev/null", teach_dec="REJECT")
            finally:
                close_conv_sinks()
                close_step_metric_sinks()

            for k, v in res_devnull.items():
                if isinstance(v, float):
                    self.assertEqual(struct.pack("!d", v), struct.pack("!d", res_empty[k]))
                    self.assertEqual(struct.pack("!d", v), struct.pack("!d", res_on_0[k]))
                else:
                    self.assertEqual(v, res_on_0[k])
            for k, v in res_gated_off.items():
                if isinstance(v, float):
                    self.assertEqual(struct.pack("!d", v), struct.pack("!d", res_gated[k]))
                else:
                    self.assertEqual(v, res_gated[k])

            # Numeric sink still has ZERO sentinel leakage.
            sink_text = next(mdir.glob("routeA-metrics-*.jsonl")).read_text(encoding="ascii")
            for s in sentinels:
                self.assertNotIn(s, sink_text)

            conv_files = list(conv_dir.glob("conversations_*.jsonl"))
            self.assertEqual(len(conv_files), 1)
            rows = [json.loads(line) for line in conv_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 3)

            r0, r1, r2 = rows
            self.assertEqual(r0["step"], 7)
            self.assertEqual(r0["split"], "train")
            self.assertEqual(r0["source_id"], "src_conv_001")
            self.assertEqual(r0["taught_id"], "var_conv_a")
            self.assertEqual(r0["route_branch"], "hard")
            self.assertEqual(r0["condition"], "hard")
            self.assertEqual([r0["group_index"], r1["group_index"], r2["group_index"]], [0, 1, 2])

            # reward_view() dialogue with teacher thinking and visible text intact.
            self.assertEqual(r0["messages"], msgs)
            self.assertIn(f"<think>{sentinels[2]}</think>", r0["messages"][0]["content"])
            self.assertIn(sentinels[3], r0["messages"][0]["content"])

            # Gates and per-variant post-test outcomes.
            self.assertEqual(r0["gates"]["judge_pass"], 1)
            self.assertEqual(r0["gates"]["gated"], 0)
            self.assertEqual(r0["gates"]["gate_fail_type"], "pass")
            self.assertFalse(r0["posttest"]["skipped_gated"])
            self.assertEqual(len(r0["posttest"]["variants"]), 2)
            v0, v1 = r0["posttest"]["variants"]
            self.assertEqual(v0["variant_id"], "src_conv_001")
            self.assertEqual(v0["attempted"], 4)
            self.assertEqual(v0["passed"], 4)
            self.assertEqual(v1["variant_id"], "var_conv_b")
            self.assertEqual(v1["attempted"], 4)
            self.assertEqual(v1["incorrect"], 4)
            self.assertEqual(len(v1["climb_outcomes"]), 4)
            self.assertTrue(all(co["outcome"] == "incorrect" for co in v1["climb_outcomes"]))
            self.assertEqual(struct.pack("!d", r0["score"]), struct.pack("!d", res_devnull["score"]))
            self.assertEqual(struct.pack("!d", r0["rasch_theta"]), struct.pack("!d", res_devnull["rasch_theta"]))

            # Gated rollout skips posttest cleanly.
            self.assertEqual(r2["gates"]["gated"], 1)
            self.assertEqual(r2["gates"]["gate_fail_type"], "teaching_only")
            self.assertTrue(r2["posttest"]["skipped_gated"])
            self.assertEqual(r2["posttest"]["variants"], [])

    def test_conv_jsonl_logging_error_resilience(self):
        with tempfile.TemporaryDirectory() as td:
            blocked_file = Path(td) / "not_a_dir"
            blocked_file.write_text("x", encoding="utf-8")
            jc = _FakeOpenAIClient(lambda _kw, _idx: _FakeCompletion('{"decision":"REJECT","reason":"r"}'))
            sc = _FakeOpenAIClient(lambda _kw, _idx: _FakeCompletion("0"))
            grader = HybridGrader(llm_caller=lambda _m: asyncio.sleep(0, result=("FALSE", "F")), backoff_base=0.0)
            try:
                with mock.patch.dict(os.environ, {"EDUARDO_CONV_DIR": str(blocked_file)}, clear=False), mock.patch(
                    "training.routeA_reward.reward_function.get_async_openai_client",
                    side_effect=lambda base_u, _env: jc if "judge" in base_u else sc,
                ):
                    res = _run(
                        route_a_reward_func(
                            data_source="bigmath",
                            ground_truth="1",
                            extra_info={
                                "problem": "p",
                                "answer": "1",
                                "source_id": "s1",
                                "route_branch": "easy",
                                "messages": [
                                    {"role": "assistant", "content": "<think>t</think>\nhint"},
                                    {"role": "user", "content": "ok"},
                                ],
                            },
                            mode="ladder_rasch",
                            judge_api_base="http://judge.local/v1",
                            student_api_base="http://student.local/v1",
                            judge_model="judge-local",
                            student_model="student-local",
                            hybrid_grader=grader,
                            enable_batch_logging=False,
                        )
                    )
                self.assertEqual(res["gated"], 1)
                self.assertAlmostEqual(res["score"], -0.2, places=12)
            finally:
                close_conv_sinks()


    def test_u_and_thinking_tokens_metrics_without_reward_change(self):
        good_msgs = [
            {"role": "assistant", "content": "<think>step one</think>\nGood visible hint"},
            {"role": "user", "content": "ok"},
        ]
        bad_msgs = [
            {"role": "assistant", "content": "<think>cutoff before closing"},
            {"role": "user", "content": "ok"},
        ]
        u_good = compute_teacher_length_u(good_msgs, enable_thinking=True)
        u_bad = compute_teacher_length_u(bad_msgs, enable_thinking=True)
        self.assertEqual(u_good["u"], 0.0)
        self.assertEqual(u_good["has_close_think_turns"], 1)
        self.assertEqual(u_good["unterminated_think_turns"], 0)
        self.assertEqual(u_bad["u"], 1.0)
        self.assertEqual(u_bad["has_close_think_turns"], 0)
        self.assertEqual(u_bad["unterminated_think_turns"], 1)

        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "metrics"
            try:
                t_start = __import__("time").monotonic_ns()
                for idx, msgs in enumerate((good_msgs, bad_msgs)):
                    jc = _FakeOpenAIClient(lambda _kw, _i: _FakeCompletion('{"decision":"OK","reason":"ok"}'))
                    sc = _FakeOpenAIClient(lambda _kw, _i: _FakeCompletion(r"\boxed{42}"))
                    grader = HybridGrader(llm_caller=lambda _m: asyncio.sleep(0, result=("FALSE", "F")), backoff_base=0.0)
                    extra = {
                        "problem": "p",
                        "answer": "42",
                        "source_id": f"u_src_{idx}",
                        "route_branch": "easy",
                        "split": "train",
                        "messages": msgs,
                        "variants": [{"variant_id": "v0", "problem": "vp", "answer": "42", "b": 0.0, "ladder_rank": 0}],
                    }
                    with mock.patch(
                        "training.routeA_reward.reward_function.get_async_openai_client",
                        side_effect=lambda base_u, _env: jc if "judge" in base_u else sc,
                    ):
                        res = _run(
                            route_a_reward_func(
                                data_source="bigmath",
                                ground_truth="42",
                                extra_info=extra,
                                mode="ladder_rasch",
                                judge_api_base="http://judge.local/v1",
                                student_api_base="http://student.local/v1",
                                judge_model="judge-local",
                                student_model="student-local",
                                hybrid_grader=grader,
                                ladder_num_climbs=2,
                                enable_batch_logging=False,
                                routeA_metrics_dir=str(mdir),
                            )
                        )
                    self.assertEqual(res["simple_u"], 0.0 if idx == 0 else 1.0)
                    self.assertGreater(res["thinking_tokens_total"], 0)
                t_end = __import__("time").monotonic_ns()
            finally:
                close_step_metric_sinks()

            agg = summarize_metrics_window(mdir, t_start, t_end, split="train")
            m = agg["metrics"]
            self.assertAlmostEqual(m["eduardo/routeC_u_mean"], 0.5, places=12)
            self.assertAlmostEqual(m["eduardo/routeC_has_close_think_turn_rate"], 0.5, places=12)
            self.assertAlmostEqual(m["eduardo/routeC_unterminated_think_turn_rate"], 0.5, places=12)
            self.assertGreater(m["eduardo/routeC_thinking_tokens_per_turn"], 0.0)

    def test_interleaved_two_workers_conv_grouping_by_step_and_source_id(self):
        worker_code = """
import asyncio, json, os, sys
from pathlib import Path
from unittest import mock

code_root = Path(sys.argv[1])
edu_repo = Path(sys.argv[2])
conv_dir = sys.argv[3]
metrics_dir = sys.argv[4]
items_json = sys.argv[5]
for p in (str(code_root), str(code_root / "training" / "a_group_pro5000"), str(edu_repo)):
    if p not in sys.path:
        sys.path.insert(0, p)

from training.routeA_reward.hybrid_grader import HybridGrader
from training.routeA_reward.reward_function import close_conv_sinks, route_a_reward_func

class FakeComp:
    def __init__(self, c):
        self.choices = [type("C", (), {"message": type("M", (), {"content": c})()})()]
class FakeClient:
    def __init__(self, c):
        self.chat = type("Chat", (), {"completions": type("Comp", (), {"create": self._create})()})()
        self._c = c
    async def _create(self, **kw):
        return FakeComp(self._c)

async def main():
    items = json.loads(items_json)
    jc = FakeClient('{"decision":"REJECT","reason":"r"}')
    sc = FakeClient("0")
    grader = HybridGrader(llm_caller=lambda _m: asyncio.sleep(0, result=("FALSE", "F")), backoff_base=0.0)
    with mock.patch.dict(os.environ, {"EDUARDO_CONV_DIR": conv_dir}, clear=False), mock.patch(
        "training.routeA_reward.reward_function.get_async_openai_client",
        side_effect=lambda base_u, _env: jc if "judge" in base_u else sc,
    ):
        for item in items:
            await route_a_reward_func(
                data_source="bigmath",
                ground_truth="1",
                extra_info={
                    "problem": "p",
                    "answer": "1",
                    "source_id": item["source_id"],
                    "taught_id": item["source_id"],
                    "route_branch": "easy",
                    "split": "train",
                    "messages": [
                        {"role": "assistant", "content": "<think>t</think>\\nhint"},
                        {"role": "user", "content": "ok"},
                    ],
                },
                mode="ladder_rasch",
                judge_api_base="http://judge.local/v1",
                student_api_base="http://student.local/v1",
                judge_model="judge-local",
                student_model="student-local",
                hybrid_grader=grader,
                enable_batch_logging=False,
                routeA_metrics_dir=metrics_dir,
            )
    close_conv_sinks()

asyncio.run(main())
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            conv_dir = td_path / "eduardo_conversations"
            mdir = td_path / "routeA-metrics"
            mdir.mkdir(parents=True)
            (mdir / "current_step.json").write_text('{"step":3,"split":"train"}', encoding="utf-8")

            # Two groups of 16 rollouts each, interleaved across two worker processes.
            all_items = []
            for i in range(16):
                all_items.append({"source_id": "group_q_alpha", "slot": i})
                all_items.append({"source_id": "group_q_beta", "slot": i})
            w0_items = [x for idx, x in enumerate(all_items) if idx % 2 == 0]
            w1_items = [x for idx, x in enumerate(all_items) if idx % 2 == 1]

            edu_repo = CODE_ROOT.parent / "EduardoRL_A组源码_20261117"
            if not edu_repo.is_dir():
                edu_repo = CODE_ROOT
            p0 = subprocess.Popen([sys.executable, "-B", "-c", worker_code, str(CODE_ROOT), str(edu_repo), str(conv_dir), str(mdir), json.dumps(w0_items)])
            p1 = subprocess.Popen([sys.executable, "-B", "-c", worker_code, str(CODE_ROOT), str(edu_repo), str(conv_dir), str(mdir), json.dumps(w1_items)])
            rc0 = p0.wait(timeout=60)
            rc1 = p1.wait(timeout=60)
            self.assertEqual(rc0, 0)
            self.assertEqual(rc1, 0)

            conv_files = sorted(conv_dir.glob("conversations_*.jsonl"))
            self.assertEqual(len(conv_files), 2)
            grouped: dict[tuple[int, str], list[dict]] = {}
            for fp in conv_files:
                for ln in fp.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    self.assertIsInstance(row["step"], int)
                    self.assertTrue(bool(row["source_id"]))
                    grouped.setdefault((row["step"], row["source_id"]), []).append(row)

            self.assertEqual(set(grouped.keys()), {(3, "group_q_alpha"), (3, "group_q_beta")})
            self.assertEqual(len(grouped[(3, "group_q_alpha")]), 16)
            self.assertEqual(len(grouped[(3, "group_q_beta")]), 16)
            for grp_rows in grouped.values():
                self.assertEqual(sorted(r["group_index"] for r in grp_rows), list(range(16)))
                self.assertEqual(len({r["uuid"] for r in grp_rows}), 16)

    def test_trainer_ckpt_disk_check_and_current_step_state_tolerance(self):
        import pro5000_config as pcfg
        from pro5000_trainer_entry import bound_trainer

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            work = td_path / "run_on_data"
            work.mkdir()
            mdir = work / "routeA-metrics"
            mdir.mkdir()
            ckpt_dir = td_path / "ckpt_on_shm"
            ckpt_dir.mkdir()

            # Default pro5000_config keeps EDUARDO_CONV_DIR=/dev/null; explicit conv_dir overrides it.
            ov_def = pcfg.build_overrides(
                base=td_path, work=work, ckpt_dir=ckpt_dir, raytmp=td_path / "ray",
                student_name="s", interaction=work / "i.yaml", total_steps=3, save_freq=2, test_freq=25,
            )
            self.assertIn("+ray_kwargs.ray_init.runtime_env.env_vars.EDUARDO_CONV_DIR=/dev/null", ov_def)
            ov_conv = pcfg.build_overrides(
                base=td_path, work=work, ckpt_dir=ckpt_dir, raytmp=td_path / "ray",
                student_name="s", interaction=work / "i.yaml", total_steps=3, save_freq=2, test_freq=25,
                eduardo_conv_dir=work / "eduardo_conversations",
            )
            self.assertIn(f"+ray_kwargs.ray_init.runtime_env.env_vars.EDUARDO_CONV_DIR={work / 'eduardo_conversations'}", ov_conv)

            class FakeLoader:
                def state_dict(self):
                    return {"_batches": 2}

            class FakeMonitor:
                def begin(self):
                    return {}
                def end(self, _snap, enforce=True):
                    return {"requests": 1, "parse": 0, "recovery": 0}
                def poll(self):
                    return None

            class DummyBase:
                def _get_gen_batch(self, batch):
                    return batch
                def _validate(self, merged=False):
                    return {"val": 1}
                def _save_checkpoint(self):
                    return "saved_ok"

            Trainer = bound_trainer(DummyBase)
            t = Trainer()
            t.global_steps = 2
            t.formal_work = work
            t.formal_routea_metrics_dir = str(mdir)
            t.formal_validation = False
            t.formal_step_state_write_failures = 0
            t.formal_ckpt_bytes_hint = 20_000_000_000
            t.formal_monitor = FakeMonitor()
            t.train_dataloader = FakeLoader()
            t.config = SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(ckpt_dir)))

            t._get_gen_batch("b")
            state = json.loads((mdir / "current_step.json").read_text(encoding="utf-8"))
            self.assertEqual(state["step"], 2)
            self.assertEqual(state["split"], "train")
            self.assertEqual(t.formal_step_state_write_failures, 0)

            t._validate()
            state_after_val = json.loads((mdir / "current_step.json").read_text(encoding="utf-8"))
            self.assertEqual(state_after_val["split"], "train")

            # Verify _save_checkpoint checks ckpt_dir (not formal_work):
            # formal_work has 1 GB (<40 GB), ckpt_dir has 100 GB (>=40 GB) -> succeeds!
            def fake_disk_usage(path_arg):
                if Path(path_arg) == ckpt_dir:
                    return SimpleNamespace(free=100_000_000_000, total=200_000_000_000, used=100_000_000_000)
                return SimpleNamespace(free=1_000_000_000, total=200_000_000_000, used=199_000_000_000)

            with mock.patch("pro5000_trainer_entry.shutil.disk_usage", side_effect=fake_disk_usage):
                self.assertEqual(t._save_checkpoint(), "saved_ok")

            # Write failure on current_step.json increments counter and does NOT crash.
            blocked = td_path / "blocked_file"
            blocked.write_text("x", encoding="utf-8")
            t.formal_routea_metrics_dir = str(blocked)
            t._get_gen_batch("b")
            self.assertEqual(t.formal_step_state_write_failures, 1)

    def test_stage2_routec_summary_and_conv_dir_stats(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "t034_stage2_pilot_mock"
            (work / "step-statistics").mkdir(parents=True)
            conv_dir = work / "eduardo_conversations"
            conv_dir.mkdir(parents=True)
            (conv_dir / "conversations_20261202_pid1.jsonl").write_text('{"a":1}\n{"a":2}\n', encoding="utf-8")
            (work / "restore_step_2.json").write_text('{"global_step":2,"data_batches":2}', encoding="utf-8")
            (work / "step2-comparison.json").write_text('{"passed":true}', encoding="utf-8")

            for st in (1, 2, 3):
                step_payload = {
                    "step": st,
                    "step_state_write_failures": 0,
                    "metrics": {"timing_s/step": T026_PILOT_STEP_SECONDS[st] * 1.05, "timing_s/gen": 900.0},
                    "phase_timings": {"gen": {"minutes": 15.0, "ms_per_token": 0.5}},
                    "telemetry": {"gen": {"gpus": {"0": {"used_mib": {"max": 50000.0}, "util_pct": {"mean": 50.0}}}}},
                    "judge_proxy": {"total_chat_requests": 1500, "non_2xx": 0, "errors": 0, "combined_busy_wall_s": 800.0},
                    "student_proxy": {"total_chat_requests": 2000, "non_2xx": 0, "combined_busy_wall_s": 500.0},
                    "queues": {"groups": {
                        "judge": {"calls": 1536, "service_p95_ms": 20000.0, "attempt_errors": 0},
                        "hybrid_grader": {"calls": 100, "service_p95_ms": 2000.0},
                    }},
                    "vote_log_counts": {"requests": 1536, "parse": 1, "recovery": 10},
                    "routeA_metrics": {
                        "metrics": {
                            "eduardo/routeA_reward_mean": -0.15,
                            "eduardo/routeA_theta_mean": 0.3,
                            "eduardo/routeA_gated_rate": 0.8,
                            "eduardo/routeA_grader_llm_calls_total": 100.0,
                            "eduardo/routeA_grader_llm_unknown_total": 0.0,
                            "eduardo/routeA_grader_tech_failed_total": 0.0,
                            "eduardo/routeA_student_failed_total": 0.0,
                            "eduardo/routeC_u_mean": 0.85,
                            "eduardo/routeC_has_close_think_turn_rate": 0.12,
                            "eduardo/routeC_unterminated_think_turn_rate": 0.88,
                            "eduardo/routeC_empty_visible_turn_rate": 0.88,
                            "eduardo/routeC_thinking_tokens_per_turn": 550.0,
                        },
                        "by_branch": {"easy": {"count": 40}, "hard": {"count": 108}, "fallback": {"count": 108}},
                        "gate_breakdown": {"teaching_only_count": 180, "leak_only_count": 15, "both_count": 10},
                        "source_ids": [f"s{i}" for i in range(16)],
                    },
                }
                (work / "step-statistics" / f"{st}.json").write_text(json.dumps(step_payload), encoding="utf-8")

            cstats = summarize_conv_dir(conv_dir, num_steps=3)
            self.assertEqual(cstats["conv_files"], 1)
            self.assertEqual(cstats["conv_lines"], 2)
            self.assertGreater(cstats["conv_bytes"], 0)

            summary = summarize_stage2_routec(work, {"tutor_gpus": [0, 1, 2, 3]}, 20_720_000_000)
            self.assertTrue(summary["gates_passed"], summary["gate_failures"])
            self.assertEqual(summary["rc"], 0)
            self.assertEqual(summary["conv_lines"], 2)
            self.assertEqual(summary["step_state_write_failures"], 0)
            self.assertAlmostEqual(summary["steps"][0]["u_mean"], 0.85, places=6)
            self.assertAlmostEqual(summary["steps"][0]["thinking_tokens_per_turn"], 550.0, places=6)


if __name__ == "__main__":
    unittest.main()
