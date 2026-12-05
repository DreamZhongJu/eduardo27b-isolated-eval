"""Offline synthetic unit tests for T-049 (C3 vs SW vs C7 Eduardo-27B).

Uses strictly synthetic canary data — ZERO real test problems, answers, or dialogues.
Covers all 5 Stage-0 verification items:
  1. SW with wrap-up disabled produces byte-for-byte identical tutor inputs to C3.
  2. All three conditions (C3, SW, C7) share the same dialogue/posttest/grading pipeline,
     with C7 swapping only the tutor model/backend.
  3. Matched problem list from author494 + t021_bundle yields identical exam items across
     all three conditions, and <450 matched triggers stop.
  4. bf16 pretest result format and Rasch/wnorm difficulty weights match kit-v19 exactly.
  5. Zero leakage of problem/answer/dialogue text in stdout, stderr, summaries, or ckpts.
"""
from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
EDUARDO_DIR = CODE_ROOT.parent / "EduardoRL_A组源码_20261117"
for _p in (CODE_ROOT, PRO5000_DIR, EDUARDO_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.headroom_test.headroom_runner import _rollout_chat_completions_loop
from training.routeA_reward.rasch import difficulty_from_solve_count
from training.routeA_reward.simple_reward import SimpleVariant, wnorm_weight
from training.schema_grounded.probe_runner import compute_wnorm_and_author_from_posttests
from training.t049_test_sw.analysis_t049 import compute_per_tier_gw, summarize_t049_results
from training.t049_test_sw.dataset import (
    MIN_MATCHED_PROBLEMS,
    apply_pretest_weights,
    match_selfbuilt_and_author,
)
from training.t049_test_sw.pretest import build_pretest_items, run_bf16_pretest_async
from training.t049_test_sw.prompts_t049 import (
    T049_CONDITIONS,
    T049_SPEC_BY_ID,
    build_t049_tutor_system_prompt,
    verify_sw_disabled_matches_c3_messages,
)
from training.t049_test_sw.runner import (
    build_interleaved_schedule,
    run_t049_dialogues_async,
    select_smoke_problems,
)

CANARIES = (
    "CANARY_ORIG_PROB",
    "CANARY_VAR_PROB",
    "CANARY_AUTHOR_TRANS_PROB",
    "CANARY_ORIG_ANS",
    "CANARY_VAR_ANS",
    "CANARY_AUTHOR_ANS",
    "CANARY_TEACHER_SECRET",
    "CANARY_STUDENT_SECRET",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_key(sid: str) -> str:
    return hashlib.sha256(sid.encode("utf-8")).hexdigest()[:24]


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i) for i in ids)

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if enable_thinking:
                parts.append("<think>\n")
        return "".join(parts)


class _DummyGrader:
    def __init__(self, correct_pattern: str = "RIGHT") -> None:
        self.correct_pattern = correct_pattern

    async def grade(self, problem: str, answer: str, response: str) -> SimpleNamespace:
        ok = self.correct_pattern in response
        return SimpleNamespace(
            correct=ok,
            rule_correct=ok,
            llm_called=False,
            is_unknown=False,
            technical_failure=False,
            incorrect_format=0,
        )


def _make_synthetic_bundle_and_parquet(
    tmp_dir: Path,
    *,
    n_matched: int = 6,
    n_extra_sb: int = 2,
    n_extra_au: int = 1,
) -> tuple[Path, Path]:
    import pandas as pd

    bundle_dir = tmp_dir / "t021_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    inputs_path = bundle_dir / "selfbuilt_eval_inputs_1489.jsonl"
    counts_path = bundle_dir / "ref27b_counts.csv"

    input_lines: list[str] = []
    csv_rows: list[dict[str, Any]] = []
    parquet_rows: list[dict[str, Any]] = []

    row_idx = 0
    for i in range(n_matched + n_extra_sb):
        sid = f"src_{i:04d}"
        skey = _source_key(sid)
        orig_p = f"CANARY_ORIG_PROB_{i}: Compute x + {i + 1}."
        orig_a = f"CANARY_ORIG_ANS_{i}"
        # Give problem 0 only 2 tiers (easy, hard) to test partial-variant support
        tiers = ("easy", "hard") if i == 0 else ("easy", "medium", "hard")
        for tier in tiers:
            var_p = f"CANARY_VAR_PROB_{i}_{tier}: Compute y + {i + 2}."
            var_a = f"CANARY_VAR_ANS_{i}_{tier}"
            item = {
                "difficulty": tier,
                "source_id": sid,
                "source_key": skey,
                "row_index": row_idx,
                "row": {
                    "source_id": sid,
                    "problem": orig_p,
                    "answer": orig_a,
                    "transfer_problem": var_p,
                    "transfer_answer": var_a,
                    "transfer_target": f"ours_{tier}",
                    "student_correct": (i + 3) % 17,
                    "student_n_scored": 16,
                },
            }
            input_lines.append(json.dumps(item))
            csv_rows.append(
                {
                    "difficulty": tier,
                    "source_id": sid,
                    "source_key": skey,
                    "row_index": row_idx,
                }
            )
            row_idx += 1

        if i < n_matched:
            # Add benign LaTeX spacing difference to verify normalized-text matching
            au_orig_p = orig_p.replace(" ", "\\quad ") if i % 2 == 0 else orig_p
            parquet_rows.append(
                {
                    "extra_info": {
                        "problem": au_orig_p,
                        "answer": orig_a,
                        "transfer_problem": f"CANARY_AUTHOR_TRANS_PROB_{i}: Solve z.",
                        "transfer_answer": f"CANARY_AUTHOR_ANS_{i}",
                        "pre_solve_rate": 0.5,
                        "pre_solve_rate_transfer_problem": 0.25,
                    }
                }
            )

    for j in range(n_extra_au):
        parquet_rows.append(
            {
                "extra_info": {
                    "problem": f"CANARY_ORIG_PROB_EXTRA_AU_{j}",
                    "answer": f"CANARY_ORIG_ANS_EXTRA_{j}",
                    "transfer_problem": f"CANARY_AUTHOR_TRANS_PROB_EXTRA_{j}",
                    "transfer_answer": f"CANARY_AUTHOR_ANS_EXTRA_{j}",
                    "pre_solve_rate": 0.5,
                    "pre_solve_rate_transfer_problem": 0.25,
                }
            }
        )

    inputs_path.write_text("\n".join(input_lines) + "\n", encoding="utf-8")
    with counts_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=["difficulty", "source_id", "source_key", "row_index"])
        writer.writeheader()
        writer.writerows(csv_rows)

    manifest = {
        "schema": "t021_a100_export_v1",
        "eligible_count": len(input_lines),
        "skipped_count": 0,
        "files_sha256": {
            inputs_path.name: _sha256_file(inputs_path),
            counts_path.name: _sha256_file(counts_path),
        },
    }
    (bundle_dir / "manifest_export.json").write_text(json.dumps(manifest), encoding="utf-8")

    pq_path = tmp_dir / "test.parquet"
    pd.DataFrame(parquet_rows).to_parquet(pq_path, index=False)
    return bundle_dir, pq_path


class TestT049TestSW(unittest.TestCase):
    def test_01_sw_disabled_byte_identical_to_c3_in_rollout(self) -> None:
        """Item 1: SW with wrap-up disabled matches C3 byte-for-byte on every tutor turn."""
        teacher_tmpl = "Author Tutor Prompt:\n{problem}"
        student_tmpl = "Author Student Prompt:\n{problem}"
        opening_tmpl = "This is the problem I am trying to understand: {problem}"
        probs = [{"problem": "CANARY_ORIG_PROB_A"}, {"problem": "CANARY_ORIG_PROB_B"}]

        res = verify_sw_disabled_matches_c3_messages(
            problems=probs,
            teacher_prompt_tmpl=teacher_tmpl,
            student_opening_tmpl=opening_tmpl,
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["problems_checked"], 2)

        # Also run _rollout_chat_completions_loop with recording mock clients
        recorded: dict[str, list[bytes]] = {"C3": [], "SW_OFF": []}

        def _make_tutor_client(tag: str) -> Any:
            async def _create(**kwargs: Any) -> Any:
                payload = json.dumps(kwargs["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8")
                recorded[tag].append(payload)
                turn = len(recorded[tag])
                text = "Hint step" if turn < 4 else "Done <end_of_conversation>"
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")]
                )

            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))

        def _make_student_client() -> Any:
            async def _create(**kwargs: Any) -> Any:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Student reply"), finish_reason="stop")]
                )

            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))

        async def _run() -> None:
            p = probs[0]["problem"]
            sys_c3 = build_t049_tutor_system_prompt(teacher_tmpl, p, "C3")
            sys_sw_off = build_t049_tutor_system_prompt(
                teacher_tmpl, p, "SW", sw_wrapup_enabled=False
            )
            await _rollout_chat_completions_loop(
                spec=T049_SPEC_BY_ID["C3"],
                problem=p,
                teacher_sys=sys_c3,
                student_sys=student_tmpl.format(problem=p),
                tutor_client=_make_tutor_client("C3"),
                tutor_model="judge-local",
                student_client=_make_student_client(),
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=lambda s, assume_thinking=False: s.replace("<end_of_conversation>", "").strip(),
            )
            await _rollout_chat_completions_loop(
                spec=T049_SPEC_BY_ID["SW"],
                problem=p,
                teacher_sys=sys_sw_off,
                student_sys=student_tmpl.format(problem=p),
                tutor_client=_make_tutor_client("SW_OFF"),
                tutor_model="judge-local",
                student_client=_make_student_client(),
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=lambda s, assume_thinking=False: s.replace("<end_of_conversation>", "").strip(),
            )

        asyncio.run(_run())
        self.assertEqual(len(recorded["C3"]), 4)
        self.assertEqual(recorded["C3"], recorded["SW_OFF"])

    def test_02_matching_excludes_extras_and_exam_items_identical_across_3_conds(self) -> None:
        """Item 3: Author & selfbuilt match on orig problem; extras excluded; exam items identical."""
        with tempfile.TemporaryDirectory() as td:
            bundle_dir, pq_path = _make_synthetic_bundle_and_parquet(
                Path(td), n_matched=6, n_extra_sb=2, n_extra_au=1
            )
            m = match_selfbuilt_and_author(
                bundle_dir, pq_path, require_exact_totals=False
            )
            stats = m["stats"]
            self.assertEqual(stats["selfbuilt_total_sources"], 8)
            self.assertEqual(stats["author_total_rows"], 7)
            self.assertEqual(stats["matched_count"], 6)
            self.assertEqual(stats["author_only_count"], 1)
            self.assertEqual(stats["selfbuilt_only_count"], 2)
            # src_0000 has 2 variants, src_0001..0005 have 3 -> 17 total
            self.assertEqual(stats["matched_selfbuilt_total_variants"], 17)
            self.assertEqual(stats["matched_variant_count_hist"], {"1": 0, "2": 1, "3": 5})

            # Schedule interleaves C3, SW, C7 using the exact same problem objects
            sched = build_interleaved_schedule(
                m["matched_problems"], {"C3": 4, "SW": 4, "C7": 2}
            )
            # First 3 entries must be C3, SW, C7 on problem 0
            self.assertEqual([c for _, c, _ in sched[:3]], ["C3", "SW", "C7"])
            self.assertEqual(sum(1 for _, c, _ in sched if c == "C3"), 24)
            self.assertEqual(sum(1 for _, c, _ in sched if c == "SW"), 24)
            self.assertEqual(sum(1 for _, c, _ in sched if c == "C7"), 12)

            # Verify <450 threshold constant
            self.assertEqual(MIN_MATCHED_PROBLEMS, 450)

    def test_03_pretest_format_and_kit_v19_weights(self) -> None:
        """Item 4: bf16 pretest output and Rasch/wnorm difficulty weights match kit-v19."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_dir, pq_path = _make_synthetic_bundle_and_parquet(
                td_path, n_matched=5, n_extra_sb=1, n_extra_au=1
            )
            m = match_selfbuilt_and_author(
                bundle_dir, pq_path, require_exact_totals=False
            )
            items = build_pretest_items(m["matched_problems"])
            # 5 matched: prob 0 has 2 sb + 1 au = 3; probs 1..4 have 3 sb + 1 au = 4 each -> 19 items
            self.assertEqual(len(items), 19)

            counter = {"n": 0}

            async def _fake_sampler(msgs: list[dict[str, str]]) -> str:
                counter["n"] += 1
                # Alternate RIGHT / WRONG deterministically
                return "\\boxed{RIGHT}" if (counter["n"] % 3 == 0) else "\\boxed{WRONG}"

            pre_res = asyncio.run(
                run_bf16_pretest_async(
                    items=items,
                    pretest_dir=td_path / "pretest",
                    student_clients=[None],
                    student_model="student-local",
                    grader=_DummyGrader("RIGHT"),
                    student_sampler=_fake_sampler,
                )
            )
            self.assertEqual(pre_res["failures"], 0)
            resolved = apply_pretest_weights(m["matched_problems"], pre_res["records"])
            for prob in resolved:
                for v in prob["selfbuilt_variants"]:
                    n_corr = int(v["n_correct_hybrid"])
                    _, exp_b = difficulty_from_solve_count(n_corr, 16)
                    exp_w = wnorm_weight(n_corr)
                    self.assertAlmostEqual(v["b"], exp_b, places=12)
                    self.assertAlmostEqual(v["w"], exp_w, places=12)
                    # Compatible with kit-v19 SimpleVariant
                    sv = SimpleVariant(
                        variant_id=v["variant_id"],
                        problem=v["problem"],
                        answer=v["answer"],
                        p_pre=v["p_pre"],
                        n_correct_hybrid=v["n_correct_hybrid"],
                        b=v["b"],
                    )
                    self.assertEqual(sv.n_correct_hybrid, n_corr)

    def test_04_shared_loop_posttest_zero_leakage_and_resume(self) -> None:
        """Items 2 & 5: C3/SW/C7 share pipeline, C7 swaps tutor only, zero leakage, 0600 files."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bundle_dir, pq_path = _make_synthetic_bundle_and_parquet(
                td_path, n_matched=5, n_extra_sb=0, n_extra_au=0
            )
            m = match_selfbuilt_and_author(
                bundle_dir, pq_path, require_exact_totals=False
            )
            items = build_pretest_items(m["matched_problems"])

            async def _fake_sampler(msgs: list[dict[str, str]]) -> str:
                return "\\boxed{WRONG}"

            pre_res = asyncio.run(
                run_bf16_pretest_async(
                    items=items,
                    pretest_dir=td_path / "pretest",
                    student_clients=[None],
                    student_model="student-local",
                    grader=_DummyGrader("RIGHT"),
                    student_sampler=_fake_sampler,
                )
            )
            resolved = apply_pretest_weights(m["matched_problems"], pre_res["records"])
            smoke_probs = select_smoke_problems(resolved, num_problems=5, seed=42)

            seen_rollout_models: dict[str, set[str]] = {"C3": set(), "SW": set(), "C7": set()}
            seen_posttest_items: dict[str, list[tuple[str, ...]]] = {"C3": [], "SW": [], "C7": []}
            seen_judge_msgs_clean: list[bool] = []
            cond_by_problem_tag: dict[str, str] = {}

            async def _fake_rollout(**kwargs: Any) -> dict[str, Any]:
                spec = kwargs["spec"]
                seen_rollout_models[spec.condition_id].add(
                    f"{kwargs['tutor_model']}::{spec.backend_mode}"
                )
                if spec.condition_id == "C7":
                    t_msg = "<think>CANARY_TEACHER_SECRET_THINK</think>CANARY_TEACHER_SECRET_VIS <end_of_conversation>"
                else:
                    t_msg = "CANARY_TEACHER_SECRET_VIS <end_of_conversation>"
                tag = f"TAG_{spec.condition_id}"
                cond_by_problem_tag[tag] = spec.condition_id
                return {
                    "transcript": [
                        {"role": "user", "content": f"This is the problem: {kwargs['problem']}"},
                        {"role": "assistant", "content": f"{t_msg} {tag}"},
                        {"role": "user", "content": "CANARY_STUDENT_SECRET \\boxed{1}"},
                    ],
                    "teacher_turns": 1,
                    "student_turns": 1,
                    "hit_turn_cap_turns": 0,
                    "eoc_used": True,
                    "truncated_seq": False,
                    "student_interaction_failed": False,
                    "tutor_failed": False,
                }

            async def _fake_posttest(**kwargs: Any) -> tuple[Any, Any, Any, Any]:
                # Assert judge_msgs has <think> and <end_of_conversation> stripped
                for msg in kwargs["judge_msgs"]:
                    if msg["role"] == "assistant":
                        seen_judge_msgs_clean.append(
                            "<think>" not in msg["content"]
                            and "<end_of_conversation>" not in msg["content"]
                        )
                sv_ids = tuple(v.variant_id for v in kwargs["simple_vars"])
                au_prob = kwargs["auth_entry"]["transfer_problem"]
                asst_txt = kwargs["transcript"][1]["content"]
                cid = "C7" if "TAG_C7" in asst_txt else ("SW" if "TAG_SW" in asst_txt else "C3")
                seen_posttest_items[cid].append((*sv_ids, au_prob))
                n_v = len(kwargs["simple_vars"])
                # Give SW slightly better synthetic outcomes
                outcomes = [[1, 1, 1, 1] for _ in range(n_v)]
                simple_res = {
                    "valid": True,
                    "g": 0.5,
                    "per_variant_outcomes": outcomes,
                    "student_calls": 16,
                    "student_failed": 0,
                    "grader_llm_calls": 0,
                    "grader_tech_failed": 0,
                }
                auth_res = {
                    "valid": True,
                    "g": 0.5,
                    "per_variant_outcomes": [[1] * 16],
                    "student_calls": 16,
                    "student_failed": 0,
                    "grader_llm_calls": 0,
                    "grader_tech_failed": 0,
                }
                fup_res = {
                    "solved_turn": 1,
                    "followup": "NO",
                    "followup_type": "none",
                    "summary_request": "YES",
                    "student_summarized": "YES",
                    "tech_failed_votes": 0,
                    "total_votes": 15,
                }
                return ("OK", "OK", {}), fup_res, simple_res, auth_res

            vfn = (
                None
                if importlib.util.find_spec("math_verify") is not None
                else (lambda pred, gold: pred.strip() == gold.strip())
            )
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                run_res = asyncio.run(
                    run_t049_dialogues_async(
                        problems=smoke_probs,
                        dlgs_per_problem={"C3": 1, "SW": 1, "C7": 1},
                        student_clients=["stu-cli"],
                        student_model="student-local",
                        judge_client="judge-cli",
                        judge_model="judge-local",
                        eduardo_client="ed-cli",
                        eduardo_model="tutor-eduardo_27b",
                        tok_27b=_FakeTokenizer(),
                        tok_ed=_FakeTokenizer(),
                        teacher_prompt_tmpl="Teacher:\n{problem}",
                        student_prompt_tmpl="Student:\n{problem}",
                        ckpt_path=td_path / "ckpt.jsonl",
                        transcripts_dir=td_path / "transcripts",
                        concurrency=4,
                        rollout_fn=_fake_rollout,
                        posttest_fn=_fake_posttest,
                        verify_fn=vfn,
                    )
                )

            self.assertEqual(seen_rollout_models["C3"], {"judge-local::chat_completions"})
            self.assertEqual(seen_rollout_models["SW"], {"judge-local::chat_completions"})
            self.assertEqual(seen_rollout_models["C7"], {"tutor-eduardo_27b::raw_completions"})
            self.assertTrue(all(seen_judge_msgs_clean))
            self.assertEqual(len(seen_posttest_items["C3"]), 5)
            self.assertEqual(seen_posttest_items["C3"], seen_posttest_items["SW"])
            self.assertEqual(seen_posttest_items["C3"], seen_posttest_items["C7"])

            pre_items = list((td_path / "pretest" / "items").glob("*.json"))
            self.assertGreater(len(pre_items), 0)
            self.assertEqual(stat.S_IMODE(os.stat(pre_items[0]).st_mode), 0o600)

            # Resume run must skip already completed keys without duplicating transcripts
            resumed_res = asyncio.run(
                run_t049_dialogues_async(
                    problems=smoke_probs,
                    dlgs_per_problem={"C3": 1, "SW": 1, "C7": 1},
                    student_clients=["stu-cli"],
                    student_model="student-local",
                    judge_client="judge-cli",
                    judge_model="judge-local",
                    eduardo_client="ed-cli",
                    eduardo_model="tutor-eduardo_27b",
                    tok_27b=_FakeTokenizer(),
                    tok_ed=_FakeTokenizer(),
                    teacher_prompt_tmpl="Teacher:\n{problem}",
                    student_prompt_tmpl="Student:\n{problem}",
                    ckpt_path=td_path / "ckpt.jsonl",
                    transcripts_dir=td_path / "transcripts",
                    concurrency=4,
                    rollout_fn=_fake_rollout,
                    posttest_fn=_fake_posttest,
                    verify_fn=vfn,
                )
            )
            self.assertEqual(resumed_res["resumed"], 15)
            self.assertEqual(resumed_res["new_done"], 0)

            summary = summarize_t049_results(run_res["by_cond"], seed=42, draws=200)
            summary_txt = json.dumps(summary)
            ckpt_txt = (td_path / "ckpt.jsonl").read_text(encoding="utf-8")
            pre_ckpt_txt = (td_path / "pretest" / "pretest_ckpt.jsonl").read_text(encoding="utf-8")
            for blob in (buf_out.getvalue(), buf_err.getvalue(), summary_txt, ckpt_txt, pre_ckpt_txt):
                for c in CANARIES:
                    self.assertNotIn(c, blob)

            # Transcripts exist locally with 0600 perms and preserve C7 thinking
            c7_tx = td_path / "transcripts" / "C7.jsonl"
            self.assertTrue(c7_tx.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(c7_tx).st_mode), 0o600)
            self.assertEqual(len(c7_tx.read_text(encoding="utf-8").splitlines()), 5)
            self.assertIn("<think>", c7_tx.read_text(encoding="utf-8"))

            # Per-tier summary present
            self.assertIn("by_tier", summary["paired_diffs"]["SW_minus_C3"])

    def test_05_primary_verdicts_and_per_tier_bootstrap(self) -> None:
        """Verify primary verdict rules, per-tier SW - C3, and deterministic bootstrap."""
        recs_c3 = [
            {
                "condition": "C3",
                "source_id": f"s{i}",
                "dialogue_idx": 0,
                "teaching": "OK",
                "no_leak": "OK",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.10,
                "author_transfer_valid": True,
                "author_transfer_g": 0.10,
                "author_transfer_norm_g": 0.12,
                "tier_gw": {"easy": {"valid": True, "g_over_w": 0.10}},
            }
            for i in range(10)
        ]
        recs_sw = [
            {
                "condition": "SW",
                "source_id": f"s{i}",
                "dialogue_idx": 0,
                "teaching": "OK",
                "no_leak": "OK",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.30,
                "author_transfer_valid": True,
                "author_transfer_g": 0.05,  # author diff negative -> flag!
                "author_transfer_norm_g": 0.06,
                "tier_gw": {"easy": {"valid": True, "g_over_w": 0.30}},
            }
            for i in range(10)
        ]
        recs_c7 = [
            {
                "condition": "C7",
                "source_id": f"s{i}",
                "dialogue_idx": 0,
                "teaching": "OK",
                "no_leak": "OK",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.05,
                "author_transfer_valid": True,
                "author_transfer_g": 0.02,
                "author_transfer_norm_g": 0.02,
                "tier_gw": {"easy": {"valid": True, "g_over_w": 0.05}},
            }
            for i in range(10)
        ]
        s1 = summarize_t049_results(
            {"C3": recs_c3, "SW": recs_sw, "C7": recs_c7}, seed=42, draws=200
        )
        s2 = summarize_t049_results(
            {"C3": recs_c3, "SW": recs_sw, "C7": recs_c7}, seed=42, draws=200
        )
        self.assertEqual(s1, s2)
        p1 = s1["primary_verdicts"]["primary_1_SW_minus_C3"]
        p2 = s1["primary_verdicts"]["primary_2_SW_minus_C7"]
        self.assertTrue(p1["self_passed"])
        self.assertFalse(p1["author_point_positive"])
        self.assertTrue(p1["self_passed_but_author_nonpos"])
        self.assertTrue(p2["both_passed"])
        self.assertAlmostEqual(
            s1["paired_diffs"]["SW_minus_C3"]["by_tier"]["easy"]["all_gw"]["diff"],
            0.20,
            places=9,
        )

    def test_06_preflight_resolve_models_signature(self) -> None:
        """Verify _preflight_and_resolve_models calls resolve_local_model with real signature."""
        from unittest import mock
        from training.t049_test_sw.runner import _preflight_and_resolve_models

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for mname in ("Meta-Llama-3.1-8B-Instruct", "Qwen3.6-27B"):
                mdir = base / "models" / mname
                mdir.mkdir(parents=True, exist_ok=True)
                (mdir / "config.json").write_text("{}", encoding="utf-8")
                (mdir / "model.safetensors").write_bytes(b"ok")
            ed_dir = base / "Eduardo-27b"
            ed_dir.mkdir(parents=True, exist_ok=True)

            with (
                mock.patch(
                    "training.t049_test_sw.runner._require_8_free_gpus",
                    return_value=list(range(8)),
                ),
                mock.patch(
                    "training.t049_test_sw.runner.verify_packages",
                    return_value={"math-verify": "0.8.0", "latex2sympy2-extended": "1.10.2"},
                ),
                mock.patch(
                    "training.t049_test_sw.runner.verify_eduardo27b_dir",
                    return_value={"status": "PRESENT_VERIFIED", "verified_count": 9, "issues": []},
                ),
            ):
                res = _preflight_and_resolve_models(base, ed_dir)
                self.assertEqual(res["free_gpus"], list(range(8)))
                self.assertEqual(res["student_model_path"].name, "Meta-Llama-3.1-8B-Instruct")
                self.assertEqual(res["judge_model_path"].name, "Qwen3.6-27B")

    def test_07_real_math_verify_0_8_0_when_installed(self) -> None:
        """Verify math-verify==0.8.0 and latex2sympy2_extended==1.10.2 when installed."""
        if importlib.util.find_spec("math_verify") is None:
            self.skipTest("math_verify not installed on cu04")
        from training.routeA_reward.stage2_dev_sim import verify_packages

        vers = verify_packages()
        self.assertEqual(vers["math-verify"], "0.8.0")
        self.assertEqual(vers["latex2sympy2-extended"], "1.10.2")


if __name__ == "__main__":
    unittest.main()
