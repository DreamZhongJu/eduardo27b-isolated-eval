"""Unit tests for T-077 Stage 3 read-only CPU recount script (kit v14, Inbox #19).

Covers:
  - Positive case: exact per-item 16-attempt recount, bit-exact score_dialogue_t051_parity
    recomputation, and 10,000-draw seed-42 paired bootstrap agreement (exits 0, T077_RECOUNT_PASS).
  - GPT Counterexample 1: 16 attempts reduced to 15 on one variant -> exits 2 & lists key.
  - GPT Counterexample 2: author-line outcomes cleared on one dialogue -> exits 2 & lists key.
  - GPT Counterexample 3: one dialogue's G/W tampered -> exits 2 & lists key.
  - Summary bootstrap endpoint tampering -> exits 2 & lists key.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

if "eduardo" not in sys.modules and importlib.util.find_spec("eduardo") is None:
    _edu = types.ModuleType("eduardo")
    _edu_metrics = types.ModuleType("eduardo.metrics")
    _edu_corr = types.ModuleType("eduardo.metrics.correctness")
    _edu_jq = types.ModuleType("eduardo.metrics.judge_quality")
    _edu_utils = types.ModuleType("eduardo.utils")
    _edu_rf = types.ModuleType("eduardo.reward_function")
    _edu_utils.grade_math_answer = lambda *a, **kw: False
    _edu_utils.strip_teacher_controls = lambda s: s
    _edu_utils.call_openai_with_retries = None
    _edu_utils.get_async_openai_client = None
    _edu_utils.get_concurrency_semaphore = None
    _edu_metrics.correctness = _edu_corr
    _edu_metrics.judge_quality = _edu_jq
    _edu.metrics = _edu_metrics
    _edu.utils = _edu_utils
    _edu.reward_function = _edu_rf
    sys.modules["eduardo"] = _edu
    sys.modules["eduardo.metrics"] = _edu_metrics
    sys.modules["eduardo.metrics.correctness"] = _edu_corr
    sys.modules["eduardo.metrics.judge_quality"] = _edu_jq
    sys.modules["eduardo.utils"] = _edu_utils
    sys.modules["eduardo.reward_function"] = _edu_rf

from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity
from training.t077_state_sft.eval_a7_b3_dev100 import (
    build_interleaved_schedule,
    summarize_a7_vs_b3,
)
from training.t077_state_sft.recount_stage3_full import (
    main as recount_main,
    recount_stage3_artifacts,
)
from training.t077_state_sft.stage3_runner import (
    build_final_tech_failure_gate,
    build_stage3_dialogue_record,
)


class TestStage3ReadOnlyRecountV14(unittest.TestCase):
    def _write_synthetic_bundle(
        self,
        root: Path,
        *,
        n_problems: int = 4,
        dlgs_per_problem: int = 2,
    ) -> tuple[Path, Path, Path, dict[str, int]]:
        sids = [f"dev_{i:03d}" for i in range(n_problems)]
        pretest_rows: list[dict[str, Any]] = []
        probs: dict[str, dict[str, Any]] = {}
        sb_item_count = 0
        for i, sid in enumerate(sids):
            # Vary 1 or 2 selfbuilt variants per problem (so total sb items = 6 for 4 problems)
            n_sb = 2 if i % 2 == 0 else 1
            sb_vars: list[dict[str, Any]] = []
            for v in range(n_sb):
                nc_pre = (4 + 3 * v + i) % 15
                vid = f"v{v + 1}"
                sb_item_count += 1
                pretest_rows.append(
                    {
                        "source_id": sid,
                        "variant_id": vid,
                        "line": "selfbuilt",
                        "n_correct_hybrid": nc_pre,
                        "n_scored": 16,
                    }
                )
                sb_vars.append(
                    {
                        "variant_id": vid,
                        "problem": f"p_{sid}_{vid}",
                        "answer": "1",
                        "p_pre": nc_pre / 16.0,
                        "n_correct_hybrid": nc_pre,
                        "b": 0.0,
                        "generation_tier": "harder" if v == 0 else "easier",
                        "pretest_tier": "hard" if nc_pre < 4 else "moderate",
                        "gen_tier_3band": "hard" if v == 0 else "easy",
                    }
                )
            au_nc_pre = (5 + i) % 14
            pretest_rows.append(
                {
                    "source_id": sid,
                    "variant_id": "author_transfer",
                    "line": "author",
                    "n_correct_hybrid": au_nc_pre,
                    "n_scored": 16,
                }
            )
            probs[sid] = {
                "source_id": sid,
                "problem": f"orig_{sid}",
                "answer": "42",
                "selfbuilt_variants": sb_vars,
                "author_variant": {
                    "variant_id": "author_transfer",
                    "problem": f"au_{sid}",
                    "answer": "9",
                    "p_pre": au_nc_pre / 16.0,
                    "n_correct_hybrid": au_nc_pre,
                    "b": 0.0,
                },
            }

        sched = build_interleaved_schedule(sids, dialogues_per_problem=dlgs_per_problem)
        recs: list[dict[str, Any]] = []
        for idx, slot in enumerate(sched):
            arm = slot["arm_id"]
            sid = slot["source_id"]
            d_idx = int(slot["dialogue_idx"])
            prob = probs[sid]
            sb_post_vars = [
                {"n_scored": 16, "n_correct": min(16, 8 + (idx % 5) + (1 if arm == "A7" else 0))}
                for _ in prob["selfbuilt_variants"]
            ]
            post_sb = {"variants": sb_post_vars}
            post_auth = {"variants": [{"n_scored": 16, "n_correct": min(16, 7 + (idx % 6))}]}
            scores = score_dialogue_t051_parity(prob, post_sb, post_auth)
            roll = {
                "messages": [
                    {"role": "assistant", "content": "think\n</think>\n\nHi <end_of_conversation>"}
                ],
                "tutor_turns": 1,
                "teacher_turns": 1,
                "blanked_turns": 0,
                "truncated_seq": False,
                "finish_reason": "end_of_conversation",
                "conversation_tokens_final": 400,
                "ever_solved": True,
                "solved_turn": 1,
                "worked_boxed_correct": True,
                "hit_10": False,
                "thinking_tokens_total": 100,
                "visible_tokens_total": 50,
            }
            rec = build_stage3_dialogue_record(
                arm_id=arm,
                sid=sid,
                d_idx=d_idx,
                cache_key=f"ck_{arm}_{sid}_{d_idx}",
                prob=prob,
                roll=roll,
                post_sb=post_sb,
                post_auth=post_auth,
                gate={"no_leak": "OK", "teaching": "OK"},
                scores=scores,
                tok_est={"thinking_tokens": 100, "visible_tokens": 50},
                calls_n=80 + idx,
                fails_n=0,
            )
            recs.append(rec)

        summary = summarize_a7_vs_b3(recs, expected_schedule=sched, n_bootstrap=10000, seed=42)
        summary["tech_failure_gate"] = build_final_tech_failure_gate(recs)

        t_path = root / "a7_b3_dev100.jsonl"
        p_path = root / "pretest_ckpt.jsonl"
        s_path = root / "stage3_eval_summary.json"
        t_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        p_path.write_text("\n".join(json.dumps(r) for r in pretest_rows) + "\n", encoding="utf-8")
        s_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        meta = {
            "n_problems": n_problems,
            "dlgs_per_problem": dlgs_per_problem,
            "sb_items_per_arm": sb_item_count,
            "au_items_per_arm": n_problems,
        }
        return t_path, p_path, s_path, meta

    def test_positive_recount_pass_and_cli_exit_0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t_path, p_path, s_path, m = self._write_synthetic_bundle(Path(td))
            res = recount_stage3_artifacts(
                transcripts_path=t_path,
                pretest_ckpt_path=p_path,
                summary_json_path=s_path,
                expected_problems=m["n_problems"],
                expected_dlgs_per_problem=m["dlgs_per_problem"],
                expected_selfbuilt_items_per_arm=m["sb_items_per_arm"],
                expected_author_items_per_arm=m["au_items_per_arm"],
                expected_attempts_per_item=16,
                n_bootstrap=10000,
                seed=42,
            )
            self.assertTrue(res["ok"], f"recount failed unexpectedly: {res}")
            self.assertEqual(res["status"], "T077_RECOUNT_PASS")
            self.assertEqual(res["score_recomputation"]["max_abs_diff_gw"], 0.0)
            self.assertEqual(res["score_recomputation"]["max_abs_diff_eduardo_g"], 0.0)
            self.assertEqual(res["bootstrap_recomputation"]["max_summary_abs_diff"], 0.0)
            exp_grand = 2 * (m["sb_items_per_arm"] + m["au_items_per_arm"]) * m["dlgs_per_problem"] * 16
            self.assertEqual(res["counts"]["grand_total_attempts"], exp_grand)

            rc = recount_main(
                [
                    "--transcripts", str(t_path),
                    "--pretest-ckpt", str(p_path),
                    "--summary-json", str(s_path),
                    "--expected-problems", str(m["n_problems"]),
                    "--expected-dlgs-per-problem", str(m["dlgs_per_problem"]),
                    "--expected-selfbuilt-items-per-arm", str(m["sb_items_per_arm"]),
                    "--expected-author-items-per-arm", str(m["au_items_per_arm"]),
                ]
            )
            self.assertEqual(rc, 0)

    def test_gpt_counterexample_1_fifteen_attempts_rejected_exit_2(self) -> None:
        """GPT counterexample 1: 16 attempts reduced to 15 on one variant must exit 2 and list key."""
        with tempfile.TemporaryDirectory() as td:
            t_path, p_path, s_path, m = self._write_synthetic_bundle(Path(td))
            rows = [json.loads(l) for l in t_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            target = rows[0]
            target["per_variant_outcomes"][0] = target["per_variant_outcomes"][0][:15]
            t_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            res = recount_stage3_artifacts(
                transcripts_path=t_path,
                pretest_ckpt_path=p_path,
                summary_json_path=s_path,
                expected_problems=m["n_problems"],
                expected_dlgs_per_problem=m["dlgs_per_problem"],
                expected_selfbuilt_items_per_arm=m["sb_items_per_arm"],
                expected_author_items_per_arm=m["au_items_per_arm"],
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "T077_RECOUNT_FAIL")
            exp_key = f"{target['arm_id']}::{target['source_id']}::{target['dialogue_idx']}::selfbuilt[0]"
            self.assertIn(exp_key, res["failing_keys"])
            rc = recount_main(
                [
                    "--transcripts", str(t_path),
                    "--pretest-ckpt", str(p_path),
                    "--summary-json", str(s_path),
                    "--expected-problems", str(m["n_problems"]),
                    "--expected-dlgs-per-problem", str(m["dlgs_per_problem"]),
                    "--expected-selfbuilt-items-per-arm", str(m["sb_items_per_arm"]),
                    "--expected-author-items-per-arm", str(m["au_items_per_arm"]),
                ]
            )
            self.assertEqual(rc, 2)

    def test_gpt_counterexample_2_empty_author_line_rejected_exit_2(self) -> None:
        """GPT counterexample 2: clearing author outcomes on one dialogue must exit 2 and list key."""
        with tempfile.TemporaryDirectory() as td:
            t_path, p_path, s_path, m = self._write_synthetic_bundle(Path(td))
            rows = [json.loads(l) for l in t_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            target = rows[1]
            target["author_per_variant_outcomes"] = []
            t_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            res = recount_stage3_artifacts(
                transcripts_path=t_path,
                pretest_ckpt_path=p_path,
                summary_json_path=s_path,
                expected_problems=m["n_problems"],
                expected_dlgs_per_problem=m["dlgs_per_problem"],
                expected_selfbuilt_items_per_arm=m["sb_items_per_arm"],
                expected_author_items_per_arm=m["au_items_per_arm"],
            )
            self.assertFalse(res["ok"])
            exp_key = f"{target['arm_id']}::{target['source_id']}::{target['dialogue_idx']}::author"
            self.assertIn(exp_key, res["failing_keys"])
            rc = recount_main(
                [
                    "--transcripts", str(t_path),
                    "--pretest-ckpt", str(p_path),
                    "--summary-json", str(s_path),
                    "--expected-problems", str(m["n_problems"]),
                    "--expected-dlgs-per-problem", str(m["dlgs_per_problem"]),
                    "--expected-selfbuilt-items-per-arm", str(m["sb_items_per_arm"]),
                    "--expected-author-items-per-arm", str(m["au_items_per_arm"]),
                ]
            )
            self.assertEqual(rc, 2)

    def test_gpt_counterexample_3_tampered_gw_and_summary_rejected_exit_2(self) -> None:
        """GPT counterexample 3: altering one dialogue's G/W (or summary CI) must exit 2 and list key."""
        with tempfile.TemporaryDirectory() as td:
            t_path, p_path, s_path, m = self._write_synthetic_bundle(Path(td))
            rows = [json.loads(l) for l in t_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            target = rows[2]
            target["wnorm_g_over_w"] = float(target["wnorm_g_over_w"]) + 1e-4
            target["tiered_gw"] = target["wnorm_g_over_w"]
            t_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            res = recount_stage3_artifacts(
                transcripts_path=t_path,
                pretest_ckpt_path=p_path,
                summary_json_path=s_path,
                expected_problems=m["n_problems"],
                expected_dlgs_per_problem=m["dlgs_per_problem"],
                expected_selfbuilt_items_per_arm=m["sb_items_per_arm"],
                expected_author_items_per_arm=m["au_items_per_arm"],
            )
            self.assertFalse(res["ok"])
            exp_key = f"{target['arm_id']}::{target['source_id']}::{target['dialogue_idx']}::score"
            self.assertIn(exp_key, res["failing_keys"])
            rc = recount_main(
                [
                    "--transcripts", str(t_path),
                    "--pretest-ckpt", str(p_path),
                    "--summary-json", str(s_path),
                    "--expected-problems", str(m["n_problems"]),
                    "--expected-dlgs-per-problem", str(m["dlgs_per_problem"]),
                    "--expected-selfbuilt-items-per-arm", str(m["sb_items_per_arm"]),
                    "--expected-author-items-per-arm", str(m["au_items_per_arm"]),
                ]
            )
            self.assertEqual(rc, 2)

        # Also verify summary CI tampering alone is rejected
        with tempfile.TemporaryDirectory() as td:
            t_path, p_path, s_path, m = self._write_synthetic_bundle(Path(td))
            s_obj = json.loads(s_path.read_text(encoding="utf-8"))
            s_obj["paired_contrasts"]["A7_minus_B3_tiered_gw"]["ci_high"] += 1e-4
            s_path.write_text(json.dumps(s_obj, indent=2), encoding="utf-8")
            res2 = recount_stage3_artifacts(
                transcripts_path=t_path,
                pretest_ckpt_path=p_path,
                summary_json_path=s_path,
                expected_problems=m["n_problems"],
                expected_dlgs_per_problem=m["dlgs_per_problem"],
                expected_selfbuilt_items_per_arm=m["sb_items_per_arm"],
                expected_author_items_per_arm=m["au_items_per_arm"],
            )
            self.assertFalse(res2["ok"])
            self.assertIn("summary::A7_minus_B3_tiered_gw::ci_high", res2["failing_keys"])


if __name__ == "__main__":
    unittest.main()
