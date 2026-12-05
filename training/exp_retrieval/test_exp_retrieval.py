"""Offline unit tests for T-044 Doctor-R1 experience retrieval (synthetic data only).

Covers all 6 Stage-0 acceptance criteria:
  1. k=0 tutor input at every turn is byte-for-byte identical to C3.
  2. Student input NEVER contains retrieved experience blocks (runtime + unit).
  3. Experience admission only takes dialogues passing BOTH gates in top 30% G/W;
     each entry's reward equals its dialogue's G/W.
  4. Coarse score (sim + 0.5*reward), top-30, dynamic threshold (mu + beta*sigma),
     novelty filter (sim < tau_novelty), and top-2 selection match Stage 2 formulas.
  5. Train/dev source_id overlap or near-duplicate (5-gram Jaccard >= 0.8) raises
     AssertionError, and sampling replaces flagged items deterministically.
  6. Zero problem statements, dialogue turns, or experience text appear in any
     stdout/stderr or numeric summary/metadata output.
"""
from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
EDUARDO_DIR = CODE_ROOT.parent / "EduardoRL_A组源码_20261117"
for _p in (CODE_ROOT, PRO5000_DIR, EDUARDO_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.exp_retrieval.data_checks import (
    assert_clean_train_dev_split,
    char_5gram_jaccard,
    sample_clean_train_problems,
)
from training.exp_retrieval.experience_repo import (
    RETRIEVAL_BLOCK_HEADER,
    ExperienceEntry,
    assert_no_retrieval_in_student_messages,
    build_c3_or_retrieval_tutor_messages,
    build_r2_tutor_messages,
    extract_experience_entries,
    format_retrieved_examples_v2,
    format_state_text,
    format_v2_state_text,
    load_experience_library,
    recompute_v2_entries_from_pruned,
    retrieve_from_arrays,
    retrieve_v2_from_arrays,
    save_experience_library,
    select_admitted_dialogues,
    truncate_student_tail,
)
from training.exp_retrieval.prune_library import (
    assert_no_excluded_ids_in_library,
    assert_query_embed_matches_library,
    extract_t041_excluded_train_ids,
    prune_experience_library,
)
from training.exp_retrieval.rollout import rollout_c3_with_retrieval
from training.exp_retrieval.stage1_runner import _print_machine_summary
from training.exp_retrieval.stage2_runner import make_async_retriever, summarize_stage2_results
from training.exp_retrieval.stage3_runner import (
    _count_question_turns,
    summarize_stage3_results,
)


class _FakeChoiceMsg:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = type("_Msg", (), {"content": content})()
        self.finish_reason = finish_reason


class _FakeResp:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.choices = [_FakeChoiceMsg(content, finish_reason)]


class _RecordingAsyncClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.recorded_messages: list[list[dict[str, str]]] = []
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        msgs = [dict(m) for m in kwargs["messages"]]
        self.recorded_messages.append(msgs)
        idx = min(len(self.recorded_messages) - 1, len(self._replies) - 1)
        return _FakeResp(self._replies[idx])


class TestExpRetrievalStage0(unittest.TestCase):
    def test_01_k0_tutor_input_byte_identical_to_c3(self) -> None:
        teacher_sys = "SYS_TEACHER_SYNTHETIC_PROMPT\nProblem: Solve synthetic x + 1 = 3."
        student_sys = "SYS_STUDENT_SYNTHETIC_PROMPT"
        transcript_t1 = [{"role": "user", "content": "This is the problem I am trying to understand: x + 1 = 3."}]
        transcript_t2 = transcript_t1 + [
            {"role": "assistant", "content": "What should we subtract from both sides?"},
            {"role": "user", "content": "Subtract 1 to get x = 2."},
        ]

        for tr in (transcript_t1, transcript_t2):
            expected_c3 = [{"role": "system", "content": teacher_sys}, *tr]
            got_none = build_c3_or_retrieval_tutor_messages(teacher_sys, tr, retrieved_experiences=None)
            got_empty = build_c3_or_retrieval_tutor_messages(teacher_sys, tr, retrieved_experiences=[])
            self.assertEqual(
                json.dumps(got_none, ensure_ascii=False),
                json.dumps(expected_c3, ensure_ascii=False),
            )
            self.assertEqual(
                json.dumps(got_empty, ensure_ascii=False),
                json.dumps(expected_c3, ensure_ascii=False),
            )

        # Also test full multi-turn rollout loop with retrieve_fn=None
        tutor_cli = _RecordingAsyncClient(
            ["Turn 1 hint?", "Turn 2 hint?", "Turn 3 hint?", "Great!\n<end_of_conversation>"]
        )
        student_cli = _RecordingAsyncClient(["Attempt 1", "Attempt 2", "Attempt 3"])
        res = asyncio.run(
            rollout_c3_with_retrieval(
                problem="Solve synthetic x + 1 = 3.",
                teacher_sys=teacher_sys,
                student_sys=student_sys,
                tutor_client=tutor_cli,
                tutor_model="judge-local",
                student_client=student_cli,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=lambda s, assume_thinking=False: s,
                retrieve_fn=None,
            )
        )
        self.assertTrue(res["eoc_used"])
        self.assertEqual(res["teacher_turns"], 4)
        for sent_msgs in tutor_cli.recorded_messages:
            self.assertEqual(sent_msgs[0]["role"], "system")
            self.assertEqual(sent_msgs[0]["content"].encode("utf-8"), teacher_sys.encode("utf-8"))

    def test_02_student_input_never_contains_retrieval_block(self) -> None:
        teacher_sys = "SYS_TEACHER_SYNTHETIC"
        student_sys = "SYS_STUDENT_SYNTHETIC"
        exp = ExperienceEntry(
            source_id="train:999",
            dialogue_idx=0,
            turn_idx=1,
            state="Synthetic source state",
            student_last_message="SENTINEL_RETRIEVED_STUDENT_MSG",
            action="SENTINEL_RETRIEVED_TUTOR_ACTION",
            reward=0.85,
        )

        def _fake_retrieve(q: str):
            return [exp], {"n_returned": 1, "top1_sim": 0.72, "retrieved_source_ids": ["train:999"]}

        tutor_cli = _RecordingAsyncClient(
            ["Hint 1", "Hint 2", "Hint 3", "Done\n<end_of_conversation>"]
        )
        student_cli = _RecordingAsyncClient(["Reply 1", "Reply 2", "Reply 3"])
        asyncio.run(
            rollout_c3_with_retrieval(
                problem="Synthetic dev problem.",
                teacher_sys=teacher_sys,
                student_sys=student_sys,
                tutor_client=tutor_cli,
                tutor_model="judge-local",
                student_client=student_cli,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=lambda s, assume_thinking=False: s,
                retrieve_fn=_fake_retrieve,
            )
        )

        # Tutor side MUST have the retrieval block prepended
        for t_msgs in tutor_cli.recorded_messages:
            self.assertTrue(t_msgs[0]["content"].startswith(RETRIEVAL_BLOCK_HEADER))
            self.assertIn("SENTINEL_RETRIEVED_TUTOR_ACTION", t_msgs[0]["content"])

        # Student side MUST NEVER see the retrieval block or retrieved text
        for s_msgs in student_cli.recorded_messages:
            for m in s_msgs:
                self.assertNotIn(RETRIEVAL_BLOCK_HEADER, m["content"])
                self.assertNotIn("SENTINEL_RETRIEVED_STUDENT_MSG", m["content"])
                self.assertNotIn("SENTINEL_RETRIEVED_TUTOR_ACTION", m["content"])

        with self.assertRaises(AssertionError):
            assert_no_retrieval_in_student_messages(
                student_sys, [{"role": "user", "content": f"{RETRIEVAL_BLOCK_HEADER} leaked"}]
            )

    def test_03_admission_both_gates_top30_and_reward_equals_gw(self) -> None:
        records = [
            # Rejected by gates even though G/W is huge
            {"source_id": "t_leak_rej", "dialogue_idx": 0, "wnorm_valid": True, "no_leak": "REJECT", "teaching": "OK", "wnorm_g_over_w": 0.99},
            {"source_id": "t_teach_rej", "dialogue_idx": 0, "wnorm_valid": True, "no_leak": "OK", "teaching": "REJECT", "wnorm_g_over_w": 0.98},
            {"source_id": "t_both_rej", "dialogue_idx": 0, "wnorm_valid": True, "no_leak": "REJECT", "teaching": "REJECT", "wnorm_g_over_w": 0.97},
            {"source_id": "t_invalid", "dialogue_idx": 0, "wnorm_valid": False, "no_leak": "OK", "teaching": "OK", "wnorm_g_over_w": 0.96},
        ]
        # 10 valid both-gates-OK records: 0.1, 0.2, ..., 1.0 -> top 30% = {0.8, 0.9, 1.0}
        problems_by_sid = {}
        transcripts_by_key = {}
        for i in range(1, 11):
            sid = f"t_{i}"
            gw = round(i * 0.1, 4)
            records.append(
                {
                    "source_id": sid,
                    "dialogue_idx": 0,
                    "wnorm_valid": True,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "wnorm_g_over_w": gw,
                }
            )
            problems_by_sid[sid] = f"SYNTH_PROB_{i}"
            transcripts_by_key[(sid, 0)] = [
                {"role": "user", "content": f"This is the problem I am trying to understand: SYNTH_PROB_{i}"},
                {"role": "assistant", "content": f"Tutor turn 1 for {i}"},
                {"role": "user", "content": f"Student reply 1 for {i}"},
                {"role": "assistant", "content": f"Tutor turn 2 for {i}\n<end_of_conversation>"},
            ]

        admitted, stats = select_admitted_dialogues(records, top_frac=0.30)
        self.assertEqual(stats["both_gates_ok_count"], 10)
        self.assertAlmostEqual(stats["top30_threshold"], 0.8, places=6)
        self.assertAlmostEqual(stats["gw_mean"], 0.55, places=6)
        self.assertAlmostEqual(stats["gw_median"], 0.55, places=6)
        self.assertEqual([r["source_id"] for r in admitted], ["t_8", "t_9", "t_10"])

        entries, info = extract_experience_entries(admitted, transcripts_by_key, problems_by_sid)
        self.assertEqual(info["admitted_dialogues"], 3)
        self.assertEqual(info["entries_extracted"], 6)
        self.assertEqual(info["unique_problems"], 3)
        for e in entries:
            expected_gw = round(int(e.source_id.split("_")[1]) * 0.1, 4)
            self.assertAlmostEqual(e.reward, expected_gw, places=6)
            self.assertNotIn("<end_of_conversation>", e.action)
            if e.turn_idx == 1:
                self.assertEqual(e.state, problems_by_sid[e.source_id])
                self.assertEqual(e.student_last_message, "")
            else:
                self.assertIn("Student: Student reply 1", e.state)

    def test_04_coarse_rerank_dynamic_and_novelty_formulas(self) -> None:
        # 35 entries in 4-D embedding space; query = [1, 0, 0, 0]
        dim = 4
        q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def _vec(cos_sim: float) -> np.ndarray:
            s = max(-0.9999, min(0.9999, cos_sim))
            return np.array([s, math.sqrt(max(0.0, 1.0 - s * s)), 0.0, 0.0], dtype=np.float32)

        entries: list[ExperienceEntry] = []
        embs_list: list[np.ndarray] = []

        # 30 base candidates: sim=0.60, reward alternates 0.20 and 0.40 -> mu=0.30
        for i in range(30):
            rew = 0.20 if i % 2 == 0 else 0.40
            entries.append(ExperienceEntry(f"base:{i}", 0, 1, f"STATE_BASE_{i}", "", f"ACT_{i}", rew))
            embs_list.append(_vec(0.60))

        # Entry 30: ultra-high sim=0.97 (>= tau_novelty=0.95) & high reward=0.90 -> enters top30, MUST be novelty-filtered
        entries.append(ExperienceEntry("too_close", 0, 1, "STATE_TOO_CLOSE", "", "ACT_CLOSE", 0.90))
        embs_list.append(_vec(0.97))

        # Entry 31: sim=0.80, low reward=0.10 -> enters coarse top30 (0.80 + 0.05 = 0.85 > 0.70), MUST fail dynamic threshold
        entries.append(ExperienceEntry("low_rew", 0, 1, "STATE_LOW_REW", "", "ACT_LOW", 0.10))
        embs_list.append(_vec(0.80))

        # Entry 32: sim=0.85, high reward=0.80 -> passes coarse, dynamic, AND novelty
        entries.append(ExperienceEntry("good_a", 0, 1, "STATE_GOOD_A", "", "ACT_GOOD_A", 0.80))
        embs_list.append(_vec(0.85))

        # Entry 33: sim=0.75, high reward=0.70 -> passes coarse, dynamic, AND novelty
        entries.append(ExperienceEntry("good_b", 0, 1, "STATE_GOOD_B", "", "ACT_GOOD_B", 0.70))
        embs_list.append(_vec(0.75))

        # Entry 34: very low coarse score (sim=0.10, reward=0.95 -> 0.575 < 0.70), dropped BEFORE reranker!
        entries.append(ExperienceEntry("low_coarse", 0, 1, "STATE_LOW_COARSE", "", "ACT_LC", 0.95))
        embs_list.append(_vec(0.10))

        lib_embs = np.vstack(embs_list)

        rerank_pref = {
            "STATE_TOO_CLOSE": 100.0,  # highest rerank, blocked by sim >= 0.95
            "STATE_LOW_REW": 99.0,     # next highest rerank, blocked by reward < tau_dynamic
            "STATE_LOW_COARSE": 98.0,  # never in coarse top-30
            "STATE_GOOD_B": 50.0,      # should come out 1st
            "STATE_GOOD_A": 40.0,      # should come out 2nd
        }

        def _rerank(query: str, docs: list[str]) -> list[float]:
            self.assertNotIn("STATE_LOW_COARSE", docs)
            return [rerank_pref.get(d, 1.0) for d in docs]

        selected, tel = retrieve_from_arrays(
            query_text="QUERY_X",
            query_emb=q_emb,
            entries=entries,
            lib_embs=lib_embs,
            rerank_fn=_rerank,
            coarse_top_n=30,
            alpha=0.5,
            beta_std=0.0,
            tau_novelty=0.95,
            top_k=2,
        )
        self.assertEqual(tel["n_candidates"], 30)
        self.assertEqual([e.source_id for e in selected], ["good_b", "good_a"])
        self.assertAlmostEqual(tel["top1_sim"], 0.75, places=5)

    def test_05_anti_leakage_overlap_and_neardup_assertions(self) -> None:
        base_text = (
            "Find the sum of all positive integers n such that n squared plus 19n plus 92 "
            "is a perfect square and n is strictly less than 500."
        )
        near_dup = (
            "Find the sum of all positive integers n such that n squared plus 19n plus 93 "
            "is a perfect square and n is strictly less than 500."
        )
        self.assertGreaterEqual(char_5gram_jaccard(base_text, near_dup), 0.8)

        dev_rows = [{"source_id": "dev_1", "problem": base_text}]
        with self.assertRaises(AssertionError):
            assert_clean_train_dev_split([{"source_id": "dev_1", "problem": "Completely different text xyz"}], dev_rows)
        with self.assertRaises(AssertionError):
            assert_clean_train_dev_split(
                [{"source_id": "tr_x", "problem": base_text.replace(" ", " \\quad ")}], dev_rows
            )
        with self.assertRaises(AssertionError):
            assert_clean_train_dev_split([{"source_id": "tr_y", "problem": near_dup}], dev_rows)

        # Sampling drops both ID overlap and near-dup and refills deterministically
        train_rows = [
            {"source_id": "dev_1", "problem": "Unrelated problem alpha one two three four"},
            {"source_id": "tr_nd", "problem": near_dup},
        ] + [
            {
                "source_id": f"tr_{i}",
                "problem": f"Distinct synthetic geometry problem number {i} with radius {i * 7 + 3} and chord {i * 11}",
            }
            for i in range(10)
        ]
        picked, stats = sample_clean_train_problems(
            train_rows, dev_rows, n_samples=5, seed=42, jaccard_threshold=0.8
        )
        self.assertEqual(len(picked), 5)
        self.assertEqual(stats["final_id_overlap_count"], 0)
        self.assertEqual(stats["final_near_dup_count"], 0)
        self.assertNotIn("dev_1", {r["source_id"] for r in picked})
        self.assertNotIn("tr_nd", {r["source_id"] for r in picked})

    def test_06_no_problem_or_dialogue_text_in_outputs(self) -> None:
        sentinels = [
            "SENTINEL_PROBLEM_TEXT_9911",
            "SENTINEL_STUDENT_UTTERANCE_8822",
            "SENTINEL_TUTOR_REPLY_7733",
        ]
        dev_rows = [
            {"source_id": "d0", "problem": "Dev synthetic unrelated problem 000"},
        ]
        train_rows = [
            {"source_id": f"tr_{i}", "problem": f"SENTINEL_PROBLEM_TEXT_9911 variant {i}"}
            for i in range(6)
        ]
        entries = [
            ExperienceEntry(
                source_id="tr_0",
                dialogue_idx=0,
                turn_idx=2,
                state="SENTINEL_PROBLEM_TEXT_9911\n\nStudent: SENTINEL_STUDENT_UTTERANCE_8822",
                student_last_message="SENTINEL_STUDENT_UTTERANCE_8822",
                action="SENTINEL_TUTOR_REPLY_7733",
                reward=0.75,
            )
        ]
        lib_embs = np.array([[0.8, 0.6, 0.0]], dtype=np.float32)

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td, redirect_stdout(out_buf), redirect_stderr(err_buf):
            picked, samp_stats = sample_clean_train_problems(train_rows, dev_rows, n_samples=4, seed=42)
            selected, ret_tel = retrieve_from_arrays(
                query_text="SENTINEL_PROBLEM_TEXT_9911",
                query_emb=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                entries=entries,
                lib_embs=lib_embs,
                rerank_fn=lambda q, ds: [1.0 for _ in ds],
            )
            lib_dir = Path(td) / "experience_library"
            meta = {"n_entries": len(entries), "n_picked": len(picked), **samp_stats}
            save_experience_library(lib_dir, entries, lib_embs, meta)
            loaded_entries, loaded_embs, loaded_meta = load_experience_library(lib_dir)
            _print_machine_summary({"status": "OK", "rc": 0, "library_entries": len(loaded_entries)})

        self.assertEqual(len(selected), 1)
        self.assertEqual(loaded_embs.shape, (1, 3))
        combined_text = "\n".join(
            [
                out_buf.getvalue(),
                err_buf.getvalue(),
                json.dumps(samp_stats),
                json.dumps(ret_tel),
                json.dumps(loaded_meta),
            ]
        )
        for s in sentinels:
            self.assertNotIn(s, combined_text)

    def test_07_zero_match_fallback_to_c3_and_file_permissions(self) -> None:
        teacher_sys = "SYS_TEACHER_C3"
        student_sys = "SYS_STUDENT_C3"
        tutor_cli = _RecordingAsyncClient(
            ["Hint 1", "Hint 2", "Hint 3", "Done\n<end_of_conversation>"]
        )
        student_cli = _RecordingAsyncClient(["Reply 1", "Reply 2", "Reply 3"])
        # retrieve_fn returns empty list (e.g. novelty/reward filtered everything)
        res = asyncio.run(
            rollout_c3_with_retrieval(
                problem="Synthetic P",
                teacher_sys=teacher_sys,
                student_sys=student_sys,
                tutor_client=tutor_cli,
                tutor_model="judge-local",
                student_client=student_cli,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=lambda s, assume_thinking=False: s,
                retrieve_fn=lambda q: ([], {"n_returned": 0, "top1_sim": None, "retrieved_source_ids": []}),
            )
        )
        self.assertEqual(len(res["retrieval_turn_stats"]), 4)
        for sent_msgs in tutor_cli.recorded_messages:
            self.assertEqual(sent_msgs[0]["content"], teacher_sys)

        with tempfile.TemporaryDirectory() as td:
            lib_dir = Path(td) / "experience_library"
            entries = [
                ExperienceEntry("s1", 0, 1, "st1", "", "act1", 0.5),
            ]
            save_experience_library(
                lib_dir,
                entries,
                np.array([[1.0, 0.0]], dtype=np.float32),
                {"n_entries": 1},
            )
            for fname in ("entries.jsonl", "embeddings.npy", "index_meta.json"):
                mode = (lib_dir / fname).stat().st_mode & 0o777
                self.assertEqual(mode, 0o600)

    def test_08_t041_excluded_ids_cannot_enter_pruned_library(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage1_dir = root / "stage1"
            src_lib_dir = stage1_dir / "experience_library"
            pruned_dir = root / "stage2" / "experience_library_pruned"

            # Synthetic T-041 matched_ids_private.json matching overlap_check.py schema
            matched_obj = {
                "selfbuilt": {
                    "D_our_train": {
                        "orig": [
                            {
                                "item_id": "sb_1",
                                "source_id": "sb_1",
                                "matched_refs": [
                                    {"row_refs": [["train:10", "orig"]]},
                                    {"row_refs": [["train:20", "orig"]]},
                                ],
                            }
                        ],
                        "variant_all": [],
                    }
                },
                "author494": {
                    "D_our_train": {
                        "orig": [
                            {
                                "item_id": "row_0",
                                "source_id": "a4_0",
                                "matched_refs": [{"row_refs": [["train:30", "orig"]]}],
                            }
                        ],
                        "variant_all": [],
                    }
                },
            }
            matched_path = root / "matched_ids_private.json"
            matched_path.write_text(json.dumps(matched_obj), encoding="utf-8")

            excluded_parsed, _ = extract_t041_excluded_train_ids(matched_path)
            self.assertEqual(excluded_parsed, {"train:10", "train:20", "train:30"})

            # Stage 1 selected 800 has train:10 and train:20; library has train:20 (2 entries) & train:99 (3 entries)
            stage1_dir.mkdir(parents=True, exist_ok=True)
            (stage1_dir / "selected_train_ids.json").write_text(
                json.dumps({"seed": 42, "source_ids": ["train:10", "train:20", "train:99", "train:100"]}),
                encoding="utf-8",
            )
            src_entries = [
                ExperienceEntry("train:20", 0, 1, "s20_1", "", "a20_1", 0.7),
                ExperienceEntry("train:99", 0, 1, "s99_1", "", "a99_1", 0.8),
                ExperienceEntry("train:20", 0, 2, "s20_2", "stu", "a20_2", 0.7),
                ExperienceEntry("train:99", 0, 2, "s99_2", "stu", "a99_2", 0.8),
                ExperienceEntry("train:100", 0, 1, "s100_1", "", "a100_1", 0.8),
            ]
            src_embs = np.eye(5, dtype=np.float32)
            save_experience_library(
                src_lib_dir,
                src_entries,
                src_embs,
                {"embedding_model": "BAAI/bge-m3", "n_entries": 5},
            )

            pruned_entries, pruned_embs, pruned_meta, excl, audit = prune_experience_library(
                stage1_dir=stage1_dir,
                pruned_lib_dir=pruned_dir,
                matched_ids_path=matched_path,
                audit_out_path=root / "prune_audit.json",
            )
            self.assertEqual(excl, {"train:10", "train:20", "train:30"})
            self.assertEqual(audit["in_800_selected_count"], 2)
            self.assertEqual(audit["in_library_problems_count"], 1)
            self.assertEqual(audit["entries_removed_count"], 2)
            self.assertEqual(audit["entries_remaining_count"], 3)
            self.assertEqual(audit["unique_problems_remaining_count"], 2)
            self.assertEqual([e.source_id for e in pruned_entries], ["train:99", "train:99", "train:100"])
            self.assertEqual(pruned_embs.shape, (3, 5))
            self.assertEqual(pruned_meta["n_entries"], 3)

            # Original Stage 1 library remains completely intact
            orig_entries, _, _ = load_experience_library(src_lib_dir)
            self.assertEqual(len(orig_entries), 5)

            # Assertion rejects excluded IDs if injected into any library
            with self.assertRaises(AssertionError):
                assert_no_excluded_ids_in_library(src_entries, excl)

            # Pre-sampling filter also prevents excluded IDs from entering sample
            train_pool = [
                {"source_id": "train:10", "problem": "Unique alpha problem one two three"},
                {"source_id": "train:20", "problem": "Unique beta problem four five six"},
                {"source_id": "train:99", "problem": "Unique gamma problem seven eight nine"},
                {"source_id": "train:100", "problem": "Unique delta problem ten eleven twelve"},
            ]
            picked, s_stats = sample_clean_train_problems(
                train_pool,
                [{"source_id": "dev:0", "problem": "Completely disjoint dev problem xyz"}],
                n_samples=2,
                seed=42,
                excluded_source_ids=excl,
            )
            self.assertEqual(s_stats["excluded_pre_count"], 2)
            self.assertEqual({r["source_id"] for r in picked}, {"train:99", "train:100"})

    def test_09_query_embed_model_must_match_library(self) -> None:
        assert_query_embed_matches_library("BAAI/bge-m3", "BAAI/bge-m3")
        with self.assertRaises(AssertionError):
            assert_query_embed_matches_library("jinaai/jina-embeddings-v3", "BAAI/bge-m3")

    def test_10_stage2_summary_metrics_and_retrieval_telemetry(self) -> None:
        r_recs = []
        c3_recs = []
        c7_recs = []
        for pid in range(10):
            sid = f"dev_{pid}"
            r_recs.append(
                {
                    "source_id": sid,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.40,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.30,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "num_turns": 4,
                    "hit_max_turns": False,
                    "visible_tokens_total": 200,
                    "retrieval_turn_stats": [
                        {"tutor_turn": 1, "n_returned": 2, "top1_sim": 0.80, "retrieved_source_ids": ["tr_1", "tr_2"]},
                        {"tutor_turn": 2, "n_returned": 1, "top1_sim": 0.70, "retrieved_source_ids": ["tr_3"]},
                        {"tutor_turn": 3, "n_returned": 0, "top1_sim": None, "retrieved_source_ids": []},
                        {"tutor_turn": 4, "n_returned": 2, "top1_sim": 0.90, "retrieved_source_ids": ["tr_1", "tr_4"]},
                    ],
                }
            )
            c3_recs.append(
                {
                    "source_id": sid,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.25,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.20,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "num_turns": 5,
                    "hit_max_turns": False,
                    "visible_tokens_total": 250,
                }
            )
            c7_recs.append(
                {
                    "source_id": sid,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.20,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.18,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "num_turns": 6,
                    "hit_max_turns": True,
                    "visible_tokens_total": 300,
                }
            )
        res = summarize_stage2_results(r_records=r_recs, c3_records=c3_recs, c7_records=c7_recs, seed=42, draws=200)
        self.assertTrue(res["primary_gate"]["primary_passed"])
        self.assertFalse(res["primary_gate"]["self_passed_but_author_negative"])
        self.assertAlmostEqual(res["primary_gate"]["self_teaching_ok_gw_diff"], 0.15, places=6)
        rt = res["retrieval_telemetry"]
        self.assertEqual(rt["total_tutor_turns"], 40)
        self.assertAlmostEqual(rt["k2_rate"], 0.50, places=6)
        self.assertAlmostEqual(rt["k1_rate"], 0.25, places=6)
        self.assertAlmostEqual(rt["k0_rate"], 0.25, places=6)
        self.assertAlmostEqual(rt["top1_sim_mean_among_hits"], 0.80, places=6)
        self.assertEqual(rt["retrieved_unique_train_problems"], 4)

    def test_11_retrieve_async_across_multiple_asyncio_run_calls(self) -> None:
        class _FakeEncoder:
            def encode(self, texts):
                return np.array([[1.0, 0.0, 0.0]] * len(texts), dtype=np.float32)

        class _FakeReranker:
            def score(self, q, docs):
                return [1.0 for _ in docs]

        entries = [
            ExperienceEntry("tr_1", 0, 1, "st1", "", "act1", 0.8),
            ExperienceEntry("tr_2", 0, 1, "st2", "", "act2", 0.8),
        ]
        lib_embs = np.array([[0.8, 0.6, 0.0], [0.8, 0.6, 0.0]], dtype=np.float32)
        retrieve_async = make_async_retriever(
            encoder=_FakeEncoder(),
            lib_entries=entries,
            lib_embs=lib_embs,
            reranker=_FakeReranker(),
            beta_std=0.0,
            tau_novelty=0.95,
        )

        async def _call_once():
            return await retrieve_async("synthetic query")

        # Must succeed across two separate asyncio.run() event loops (smoke -> full)
        sel1, tel1 = asyncio.run(_call_once())
        sel2, tel2 = asyncio.run(_call_once())
        self.assertEqual(len(sel1), 2)
        self.assertEqual(len(sel2), 2)
        self.assertEqual(tel1["n_returned"], 2)
        self.assertEqual(tel2["n_returned"], 2)

    def test_12_stage3_r2_placement_only_last_user_msg_system_and_prior_byte_identical_to_c3(self) -> None:
        teacher_sys = "SYS_TEACHER_C3_EXACT"
        transcript = [
            {"role": "user", "content": "This is the problem I am trying to understand: x^2=9."},
            {"role": "assistant", "content": "What happens when you take square roots?"},
            {"role": "user", "content": "Maybe x = 3 only?"},
        ]
        e1 = ExperienceEntry("tr_1", 0, 2, "stu state 1", "I tried x=3", "Check negative roots?", 0.8)
        e2 = ExperienceEntry("tr_2", 0, 2, "stu state 2", "Forgot sign", "What about -3?", 0.6)

        c3_msgs = [{"role": "system", "content": teacher_sys}, *transcript]
        r2_msgs = build_r2_tutor_messages(teacher_sys, transcript, retrieved_experiences=[e1, e2])

        # System prompt and all prior history turns MUST be byte-identical to C3
        self.assertEqual(len(r2_msgs), len(c3_msgs))
        self.assertEqual(r2_msgs[0]["content"].encode("utf-8"), c3_msgs[0]["content"].encode("utf-8"))
        for idx in range(1, len(c3_msgs) - 1):
            self.assertEqual(
                json.dumps(r2_msgs[idx], ensure_ascii=False),
                json.dumps(c3_msgs[idx], ensure_ascii=False),
            )
            self.assertNotIn(RETRIEVAL_BLOCK_HEADER, r2_msgs[idx]["content"])

        # ONLY final user message gets retrieval block + blank line + student utterance
        expected_block = format_retrieved_examples_v2([e1, e2])
        self.assertEqual(r2_msgs[-1]["role"], "user")
        self.assertEqual(
            r2_msgs[-1]["content"],
            f"{expected_block}\n\n{transcript[-1]['content']}",
        )

        # k=0 (None / empty) is byte-identical to C3 across every message
        c3p_msgs = build_r2_tutor_messages(teacher_sys, transcript, retrieved_experiences=None)
        self.assertEqual(
            json.dumps(c3p_msgs, ensure_ascii=False),
            json.dumps(c3_msgs, ensure_ascii=False),
        )

    def test_13_stage3_no_retrieval_in_history_or_student_input(self) -> None:
        teacher_sys = "SYS_TEACHER_V2"
        student_sys = "SYS_STUDENT_V2"
        seen_turns: list[int] = []

        def _fake_v2_retrieve(turn_num: int, q_text: str):
            seen_turns.append(turn_num)
            e = ExperienceEntry(
                "tr_src",
                0,
                turn_num,
                q_text,
                f"SENTINEL_V2_STU_{turn_num}",
                f"SENTINEL_V2_TUTOR_{turn_num}",
                0.7,
            )
            return [e], {
                "n_returned": 1,
                "top1_sim": 0.72,
                "retrieved_source_ids": ["tr_src"],
                "retrieved_dialogue_keys": ["tr_src::0"],
            }

        tutor_cli = _RecordingAsyncClient(
            ["Hint 1?", "Hint 2?", "Hint 3?", "Nice work!\n<end_of_conversation>"]
        )
        student_cli = _RecordingAsyncClient(["Resp 1", "Resp 2", "Resp 3"])
        res = asyncio.run(
            rollout_c3_with_retrieval(
                problem="Synthetic Stage 3 problem.",
                teacher_sys=teacher_sys,
                student_sys=student_sys,
                tutor_client=tutor_cli,
                tutor_model="judge-local",
                student_client=student_cli,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=lambda s, assume_thinking=False: s,
                retrieve_fn=_fake_v2_retrieve,
                retrieval_mode="v2",
                token_count_fn=lambda s: len(s.split()),
            )
        )
        self.assertEqual(seen_turns, [1, 2, 3, 4])
        # Transcript history MUST NEVER contain any retrieval block
        self.assertNotIn(RETRIEVAL_BLOCK_HEADER, json.dumps(res["transcript"], ensure_ascii=False))
        # Each turn's tutor input: ONLY msgs[-1] has retrieval block; system & msgs[1:-1] NEVER do
        for t_idx, sent_msgs in enumerate(tutor_cli.recorded_messages, 1):
            self.assertEqual(sent_msgs[0]["content"], teacher_sys)
            for h in sent_msgs[1:-1]:
                self.assertNotIn(RETRIEVAL_BLOCK_HEADER, h["content"])
            self.assertIn(RETRIEVAL_BLOCK_HEADER, sent_msgs[-1]["content"])
            self.assertIn(f"SENTINEL_V2_TUTOR_{t_idx}", sent_msgs[-1]["content"])
            # Prior turn's retrieval sentinel MUST NOT bleed into later turns
            if t_idx > 1:
                for h in sent_msgs[1:-1]:
                    self.assertNotIn(f"SENTINEL_V2_TUTOR_{t_idx - 1}", h["content"])

        # Student side NEVER sees retrieval block
        for s_msgs in student_cli.recorded_messages:
            for m in s_msgs:
                self.assertNotIn(RETRIEVAL_BLOCK_HEADER, m["content"])
                self.assertNotIn("SENTINEL_V2_TUTOR", m["content"])

    def test_14_stage3_turn_bucketing_pure_similarity_and_distinct_dialogues(self) -> None:
        q_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        def _vec(cos_sim: float) -> np.ndarray:
            return np.array([cos_sim, math.sqrt(max(0.0, 1.0 - cos_sim * cos_sim)), 0.0], dtype=np.float32)

        entries: list[ExperienceEntry] = []
        embs_list: list[np.ndarray] = []

        # 30 turn>=2 distractors with sim=0.50 and huge reward=1.0
        for i in range(30):
            entries.append(ExperienceEntry(f"dist:{i}", 0, 2, f"DIST_S_{i}", f"stu {i}", f"ACT_{i}", 1.0))
            embs_list.append(_vec(0.50))

        # Turn-1 entry with ultra-high sim=0.90 — MUST NOT be returned on query_turn>=2
        entries.append(ExperienceEntry("t1_only", 0, 1, "T1_PROBLEM", "", "ACT_T1", 0.9))
        embs_list.append(_vec(0.90))

        # Two entries from SAME dialogue (same_dlg, dlg=0) on turn 2 & 3 with high sim=0.80, reward=0.0
        # Pure similarity puts them in top-30 ahead of sim=0.50, reward=1.0 distractors!
        entries.append(ExperienceEntry("same_dlg", 0, 2, "SAME_A", "stu A", "ACT_SAME_A", 0.0))
        embs_list.append(_vec(0.80))
        entries.append(ExperienceEntry("same_dlg", 0, 3, "SAME_B", "stu B", "ACT_SAME_B", 0.0))
        embs_list.append(_vec(0.81))

        # Entry from DIFFERENT dialogue (diff_dlg, dlg=0) on turn 4 with sim=0.75, reward=0.0
        entries.append(ExperienceEntry("diff_dlg", 0, 4, "DIFF_C", "stu C", "ACT_DIFF_C", 0.0))
        embs_list.append(_vec(0.75))

        # Too-novel entry (sim=0.96 >= 0.95) on turn 2 -> MUST be filtered by novelty
        entries.append(ExperienceEntry("too_close", 0, 2, "TOO_CLOSE", "stu X", "ACT_CLOSE", 0.9))
        embs_list.append(_vec(0.96))

        lib_embs = np.vstack(embs_list)
        rerank_scores_map = {
            "TOO_CLOSE": 200.0,
            "SAME_B": 100.0,
            "SAME_A": 99.0,  # same dialogue as SAME_B -> must be skipped!
            "DIFF_C": 50.0,   # must be picked 2nd!
            "T1_PROBLEM": 300.0,
        }

        def _rerank_t2(q: str, docs: Sequence[str]) -> list[float]:
            self.assertNotIn("T1_PROBLEM", docs)
            return [rerank_scores_map.get(d, 1.0) for d in docs]

        sel_t2, tel_t2 = retrieve_v2_from_arrays(
            query_turn=2,
            query_text="student turn 2 query",
            query_emb=q_emb,
            entries=entries,
            lib_embs=lib_embs,
            rerank_fn=_rerank_t2,
            coarse_top_n=30,
            tau_novelty=0.95,
            top_k=2,
        )
        # Zero-reward entries SAME_B & DIFF_C must survive (no dynamic reward filter),
        # SAME_A skipped due to distinct-dialogue rule, T1_PROBLEM excluded by turn bucket!
        self.assertEqual([e.source_id for e in sel_t2], ["same_dlg", "diff_dlg"])
        self.assertEqual(len(set(tel_t2["retrieved_dialogue_keys"])), 2)

        # Now query_turn=1: MUST ONLY consider turn_idx==1 entries (only T1_PROBLEM)
        def _rerank_t1(q: str, docs: Sequence[str]) -> list[float]:
            self.assertEqual(list(docs), ["T1_PROBLEM"])
            return [10.0]

        sel_t1, tel_t1 = retrieve_v2_from_arrays(
            query_turn=1,
            query_text="dev problem text",
            query_emb=q_emb,
            entries=entries,
            lib_embs=lib_embs,
            rerank_fn=_rerank_t1,
            coarse_top_n=30,
            tau_novelty=0.95,
            top_k=2,
        )
        self.assertEqual([e.source_id for e in sel_t1], ["t1_only"])
        self.assertEqual(tel_t1["n_eligible"], 1)

        # Also test recompute_v2_entries_from_pruned
        recomputed = recompute_v2_entries_from_pruned(
            [
                ExperienceEntry("p1", 0, 1, "ORIG_PROBLEM_TXT", "", "a1", 0.5),
                ExperienceEntry("p1", 0, 2, "ORIG_PROBLEM_TXT\n\nStudent: ONLY_STU_MSG", "ONLY_STU_MSG", "a2", 0.5),
            ]
        )
        self.assertEqual(recomputed[0].state, "ORIG_PROBLEM_TXT")
        self.assertEqual(recomputed[1].state, "ONLY_STU_MSG")
        self.assertEqual(format_v2_state_text("PROB_A", "STU_B", 1), "PROB_A")
        self.assertEqual(format_v2_state_text("PROB_A", "STU_B", 2), "STU_B")

    def test_15_stage3_student_example_truncated_to_last_300_chars_and_summary(self) -> None:
        long_stu = "HEAD_DROP_" + ("a" * 350) + "_TAIL_KEEP_END"
        self.assertGreater(len(long_stu), 300)
        tail = truncate_student_tail(long_stu, max_chars=300)
        self.assertEqual(len(tail), 300)
        self.assertTrue(tail.endswith("_TAIL_KEEP_END"))
        self.assertNotIn("HEAD_DROP_", tail)

        block = format_retrieved_examples_v2(
            [ExperienceEntry("tr_1", 0, 2, "st", long_stu, "Tutor question?", 0.8)]
        )
        self.assertNotIn("HEAD_DROP_", block)
        self.assertIn("_TAIL_KEEP_END", block)
        for line in block.splitlines():
            if line.startswith("Student: "):
                self.assertEqual(len(line[len("Student: ") :]), 300)

        # Question count helper & Stage 3 summary
        qt, tot = _count_question_turns(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Why do that?"},
                {"role": "assistant", "content": "Try again."},
                {"role": "assistant", "content": "下一步呢？"},
            ],
            lambda s, assume_thinking=False: s,
        )
        self.assertEqual((qt, tot), (2, 3))

        r2_recs, c3p_recs, c3_recs, c7_recs = [], [], [], []
        for i in range(6):
            sid = f"d_{i}"
            r2_recs.append(
                {
                    "source_id": sid,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.42,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.30,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "num_turns": 4,
                    "hit_max_turns": False,
                    "visible_tokens_total": 200,
                    "tutor_question_turns": 3,
                    "retrieval_turn_stats": [
                        {"tutor_turn": 1, "has_retrieval_block": True, "retrieval_block_tokens": 100, "n_returned": 2, "top1_sim": 0.60, "retrieved_source_ids": ["t1", "t2"], "retrieved_dialogue_keys": ["t1::0", "t2::0"]},
                        {"tutor_turn": 2, "has_retrieval_block": True, "retrieval_block_tokens": 120, "n_returned": 2, "top1_sim": 0.70, "retrieved_source_ids": ["t1", "t3"], "retrieved_dialogue_keys": ["t1::0", "t3::0"]},
                        {"tutor_turn": 3, "has_retrieval_block": True, "retrieval_block_tokens": 110, "n_returned": 1, "top1_sim": 0.80, "retrieved_source_ids": ["t4"], "retrieved_dialogue_keys": ["t4::0"]},
                        {"tutor_turn": 4, "has_retrieval_block": False, "retrieval_block_tokens": 0, "n_returned": 0, "top1_sim": None, "retrieved_source_ids": [], "retrieved_dialogue_keys": []},
                    ],
                }
            )
            for lst, gw, qt_cnt in ((c3p_recs, 0.25, 2), (c3_recs, 0.26, 2), (c7_recs, 0.20, 1)):
                lst.append(
                    {
                        "source_id": sid,
                        "wnorm_valid": True,
                        "wnorm_g_over_w": gw,
                        "author_transfer_valid": True,
                        "author_transfer_g": 0.20,
                        "no_leak": "OK",
                        "teaching": "OK",
                        "num_turns": 4,
                        "hit_max_turns": False,
                        "visible_tokens_total": 200,
                        "tutor_question_turns": qt_cnt,
                    }
                )
        s3 = summarize_stage3_results(
            r2_records=r2_recs, c3p_records=c3p_recs, c3_records=c3_recs, c7_records=c7_recs, seed=42, draws=200
        )
        self.assertTrue(s3["primary_gate"]["primary_passed"])
        rt = s3["retrieval_telemetry"]
        self.assertAlmostEqual(rt["retrieval_block_tokens_mean"], 110.0, places=5)
        self.assertAlmostEqual(rt["top1_sim_mean_turn1"], 0.60, places=5)
        self.assertAlmostEqual(rt["top1_sim_mean_turn2_plus"], 0.75, places=5)
        self.assertEqual(rt["retrieved_unique_train_problems"], 4)
        self.assertAlmostEqual(rt["max_single_dialogue_share"], 0.40, places=5)
        self.assertAlmostEqual(s3["conditions"]["R2"]["tutor_question_mark_turn_rate"]["mean"], 0.75, places=5)


if __name__ == "__main__":
    unittest.main()
